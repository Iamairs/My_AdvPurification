"""Train a bounded detail branch on actual native DDIM states, with frozen bias correction."""

import argparse
import json
import random
import time

import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.bias import box, synthetic
from advpur.research.diffpure.profile_interval import profile
from advpur.research.diffpure.step_geometry import (
    StepCorrection,
    ddim_steps,
    ddim_transition,
)

from eval_bias import load_models


def balanced_indices(data, per_class, seed):
    groups = {name: [] for name in data.classes}
    for j, row in enumerate(data.records):
        groups[row["class"]].append(j)
    rng = random.Random(seed)
    for indices in groups.values():
        rng.shuffle(indices)
    if not 1 <= per_class <= min(map(len, groups.values())):
        raise ValueError("Invalid training cohort size")
    return [g[i] for i in range(per_class) for g in groups.values()]


@torch.no_grad()
def collect(config, meta, paired, indices, anchor, device, seed, logfile):
    model, process, info = load_diffusion(config, device)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(
        config["purification"],
        sampler="ddim",
        noise_steps=180,
        sampling_steps=20,
        ddim_eta=0.0,
    )
    pur = DiffusionPurifier(
        model, process, config["diffusion"]["model"], sampling
    ).eval()
    timeline = ddim_steps(180, 20)
    generator = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    items = []
    start = time.perf_counter()
    for first in range(0, len(indices), 8):
        batch = indices[first : first + 8]
        x, adv, _, ids = zip(*(paired[j] for j in batch))
        clean = torch.stack(x).to(device)
        corrupt = torch.stack(adv).to(device)
        assert (clean - corrupt).abs().max() <= 8 / 255 + 2e-6
        sim = synthetic(clean, first // 8)
        corrupt[1::2] = sim[1::2]
        observed = torch.cat((clean, corrupt))
        noise = torch.randn(clean.shape, device=device, generator=generator).repeat(
            2, 1, 1, 1
        )
        time_start = torch.full((len(observed),), 179, device=device, dtype=torch.long)
        state = process.q_sample(2 * observed - 1, time_start, noise=noise)
        picked = {0, 1 + (first // 8) % 9}
        field = 2 * anchor(observed)
        want = profile(clean)
        for j in reversed(range(len(timeline))):
            tick = timeline[j]
            t = torch.full((len(state),), tick, device=device, dtype=torch.long)
            z = process.p_mean_variance(pur.noise_model, state, t, clip_denoised=True)[
                "pred_xstart"
            ]
            if j in picked:
                items.append(
                    dict(
                        observed=observed.cpu().chunk(2),
                        estimate=((z + 1) * 0.5).cpu().chunk(2),
                        offset=field.cpu().chunk(2),
                        want=want.cpu(),
                        tick=t[: len(clean)].cpu(),
                        ids=list(ids),
                    )
                )
            prev = timeline[j - 1] if j else -1
            state = ddim_transition(
                state,
                z,
                process.alphas_cumprod[tick],
                process.alphas_cumprod[prev] if prev >= 0 else 1.0,
            )
        row = dict(
            phase="native_trajectory",
            n=first + len(batch),
            seconds=round(time.perf_counter() - start, 1),
        )
        with logfile.open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)
        if first % 32 == 0 or first + len(batch) == len(indices):
            print(row, flush=True)
    return {
        k: torch.stack([torch.cat([r[k][path] for r in items]) for path in range(2)])
        for k in ("observed", "estimate", "offset")
    } | {k: torch.cat([r[k] for r in items]) for k in ("want", "tick")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--per-class", type=int, default=32)
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    torch.set_num_threads(3)
    seed = 20261222
    device = torch.device("cuda")
    data = make_dataset(config, "train")
    pairs = PairedDataset(data, ROOT / args.pairs)
    meta_anchor = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert (
        pair_hash == meta_anchor["pair_hash"]
        and data.content_sha256 == meta_anchor["train"]
    )
    indices = balanced_indices(data, args.per_class, seed)
    anchor = load_models(root, device, include_mixed=True)["anchor_mean"]
    out = root / "spatial" / f"detail_geometry_{args.per_class}_{args.steps}"
    out.mkdir(exist_ok=False)
    log = out / "log.jsonl"
    protocol = dict(
        seed=seed,
        train=data.content_sha256,
        pair_hash=pair_hash,
        pretrained=meta["checkpoint"],
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        train_ids=[data.records[i]["output"] for i in indices],
        n=len(indices),
        steps=args.steps,
        batch=12,
        ddim_steps=20,
        noise_steps=180,
        cap=2 / 255,
        captured_steps="0 and one late step from indices 1-9",
        loss=dict(profile_attack=1, profile_clean=0.5, clean_edit=0.25, bias_drift=1),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")
    cache = collect(config, meta, pairs, indices, anchor, device, seed, log)
    assert len(cache["tick"]) == 2 * len(indices)
    torch.manual_seed(seed)
    model = StepCorrection(cap=2 / 255, detail_only=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, args.steps, eta_min=0.0001
    )
    clock = time.perf_counter()
    window = []
    for i in range(args.steps):
        ii = torch.randint(len(cache["tick"]), (12,))
        obs = cache["observed"][:, ii].flatten(0, 1).to(device)
        base = cache["estimate"][:, ii].flatten(0, 1).to(device)
        bias = cache["offset"][:, ii].flatten(0, 1).to(device)
        want = cache["want"][ii].to(device)
        tick = cache["tick"][ii].to(device).repeat(2)
        d = model(obs, base, tick)
        after = (base + d - bias).clamp(0, 1)
        clean_shape, adv_shape = profile(after).chunk(2)
        exact = (255 * (adv_shape - want)).square().mean()
        clean_geom = (255 * (clean_shape - want)).square().mean()
        unchanged = (255 * d.chunk(2)[0]).square().mean()
        coarse = (255 * box(d, 9)).square().mean()
        loss = exact + 0.5 * clean_geom + 0.25 * unchanged + coarse
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        window.append(torch.stack((exact, clean_geom, unchanged, coarse)).detach())
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == args.steps:
            row = dict(
                phase="train",
                step=i + 1,
                seconds=round(time.perf_counter() - clock, 1),
                loss=torch.stack(window).mean(0).tolist(),
            )
            window.clear()
            with log.open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
            torch.save(
                dict(step=i + 1, protocol=protocol, state=model.state_dict()),
                out / "next.pt",
            )
            (out / "next.pt").replace(out / "last.pt")


if __name__ == "__main__":
    main()
