"""Train matched reverse-step corrections with and without SAR profile supervision."""

import argparse
import json
import time

import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset
from advpur.common.models.diffusion import load_diffusion
from advpur.research.diffpure.bias import box, synthetic
from advpur.research.diffpure.profile_interval import profile
from advpur.research.diffpure.step_geometry import StepCorrection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.steps <= 0:
        p.error("positive step count required")
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    device = torch.device("cuda")
    torch.set_num_threads(3)
    seed = 20261221
    torch.manual_seed(seed)
    data = make_dataset(config, "train")
    pairs = PairedDataset(data, ROOT / args.pairs)
    reference = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert (
        reference["train"] == data.content_sha256
        and reference["pair_hash"] == pair_hash
    )
    n = len(data)
    chips = torch.empty((n, 1, 128, 128), dtype=torch.float32)
    attacks = torch.empty_like(chips)
    for i in range(n):
        chips[i], attacks[i], _, _ = pairs[i]
    assert (chips - attacks).abs().max() <= 8 / 255 + 2e-6
    # Keep the cache on CPU so the 4 GB card can share work with evaluations.
    score, process, source = load_diffusion(config, device)
    assert source["sha256"] == meta["checkpoint"] and not any(
        p.requires_grad for p in score.parameters()
    )
    score.eval()
    heads = torch.nn.ModuleDict(
        dict(lowband=StepCorrection(), geometry=StepCorrection())
    ).to(device)
    heads["geometry"].load_state_dict(heads["lowband"].state_dict())
    optimizer = torch.optim.AdamW(heads.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=0.00005
    )
    gen = torch.Generator().manual_seed(seed)
    outf = root / "spatial" / f"step_geometry_{args.steps}"
    outf.mkdir(exist_ok=args.resume)
    protocol = dict(
        seed=seed,
        pretrained=source["sha256"],
        train=data.content_sha256,
        pairs=pair_hash,
        n=n,
        steps=args.steps,
        batch=4,
        noise_index=[0, 179],
        cap=4 / 255,
        loss=dict(pair_lowband=1, clean_edit=1, shape_attack=1, shape_clean=0.5),
    )
    first = 0
    ckpt = outf / "last.pt"
    if args.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["protocol"] == protocol
        heads.load_state_dict(state["heads"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        gen.set_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        first = state["step"]
    else:
        (outf / "protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf8"
        )
    start = time.perf_counter()
    window = []
    for i in range(first, args.steps):
        ix = torch.randint(n, (4,), generator=gen)
        x = chips[ix].to(device)
        observed = attacks[ix].to(device)
        obs_sim = synthetic(x, i)
        observed[2:] = obs_sim[2:]
        rand = torch.randn_like(x)
        ticks = torch.randint(180, (4,), device=device)
        t = ticks.repeat(2)
        with torch.no_grad():
            states = process.q_sample(
                2 * torch.cat((x, observed)) - 1, t, noise=rand.repeat(2, 1, 1, 1)
            )
            prior = process.p_mean_variance(score, states, t, clip_denoised=True)[
                "pred_xstart"
            ]
            z_clean, z_obs = ((prior + 1) * 0.5).chunk(2)
            geom = profile(x)
        loss_batch = []
        for name, model in heads.items():
            dc, da = model(
                torch.cat((x, observed)), torch.cat((z_clean, z_obs)), t
            ).chunk(2)
            qa = (z_obs + da).clamp(0, 1)
            qc = (z_clean + dc).clamp(0, 1)
            paired_loss = (255 * box(qa - qc, 9)).square().mean()
            anchor = (255 * dc).square().mean()
            shape = (255 * (profile(qa) - geom)).square().mean() + 0.5 * (
                255 * (profile(qc) - geom)
            ).square().mean()
            loss = paired_loss + anchor + (shape if name == "geometry" else 0)
            loss_batch.append((loss, paired_loss, anchor, shape))
        result = torch.stack([torch.stack(r) for r in loss_batch])
        if not torch.isfinite(result).all():
            raise FloatingPointError(i)
        optimizer.zero_grad(set_to_none=True)
        result[:, 0].sum().backward()
        optimizer.step()
        scheduler.step()
        window.append(result.detach())
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == args.steps:
            row = dict(
                step=i + 1,
                loss=torch.stack(window).mean(0).tolist(),
                seconds=round(time.perf_counter() - start, 1),
            )
            window.clear()
            with (outf / "log.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
            state = dict(
                protocol=protocol,
                step=i + 1,
                heads=heads.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                cpu_rng=gen.get_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            )
            torch.save(state, outf / "next.pt")
            (outf / "next.pt").replace(ckpt)
            if (i + 1) % 250 == 0 or i + 1 == args.steps:
                torch.save(heads.state_dict(), outf / f"heads_{i+1}.pt")


if __name__ == "__main__":
    main()
