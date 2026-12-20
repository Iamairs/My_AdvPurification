"""Train clean-trajectory vs raw-image reference heads on shared native DDIM paths."""

import argparse
import json
import time

import torch
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset
from advpur.common.artifacts import file_hash
from advpur.research.diffpure.view_reference import (
    ProfileReference,
    trajectory_features,
)

from eval_bias import load_models
from train_detail_geometry import balanced_indices, collect


@torch.no_grad()
def compact(trajectory, device, terminal_only):
    positions = (
        (trajectory["tick"] == 0).nonzero().flatten()
        if terminal_only
        else torch.arange(len(trajectory["tick"]))
    )
    estimates = []
    frames = []
    raw = []
    for ix in positions.split(24):
        obs = trajectory["observed"][:, ix].flatten(0, 1).to(device)
        mid = trajectory["estimate"][:, ix].flatten(0, 1).to(device)
        bias = trajectory["offset"][:, ix].flatten(0, 1).to(device)
        profiles, feat = trajectory_features(obs, (obs - bias).clamp(0, 1), mid)
        estimates.append(torch.stack(profiles.chunk(2)).cpu())
        frames.append(torch.stack(feat.chunk(2)).cpu())
        raw.append(trajectory["want"][ix])
    return dict(
        profile=torch.cat(estimates, 1),
        features=torch.cat(frames, 1),
        raw=torch.cat(raw),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--per-class", type=int, default=24)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    seed = 20261224
    device = torch.device("cuda")
    torch.set_num_threads(3)
    ds = make_dataset(cfg, "train")
    paired = PairedDataset(ds, ROOT / args.pairs)
    idx = balanced_indices(ds, args.per_class, seed)
    shared = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert shared["train"] == ds.content_sha256 and shared["pair_hash"] == pair_hash
    anchor = load_models(root, device, include_mixed=True)["anchor_mean"]
    folder = root / "spatial" / f"trajectory_reference_{args.per_class}_{args.steps}"
    folder.mkdir(exist_ok=False)
    log = folder / "log.jsonl"
    protocol = dict(
        seed=seed,
        train=ds.content_sha256,
        pairs=pair_hash,
        pretrained=meta["checkpoint"],
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        train_ids=[ds.records[i]["output"] for i in idx],
        steps=args.steps,
        batch=24,
        sampler="ddim",
        noise_steps=180,
        sampling_steps=20,
        terminal_only=True,
        outputs=["raw_target", "clean_trajectory_target"],
        cap=4 / 255,
        channels=7,
    )
    (folder / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf8"
    )
    caches = compact(
        collect(cfg, meta, paired, idx, anchor, device, seed, log), device, True
    )
    assert len(caches["raw"]) == len(idx)
    torch.save(
        dict(protocol=protocol, observations=caches),
        folder / "terminal_profile_cache.pt",
    )
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = torch.nn.ModuleDict(
        {name: ProfileReference(channels=7) for name in protocol["outputs"]}
    ).to(device)
    model["clean_trajectory_target"].load_state_dict(model["raw_target"].state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=0.0001
    )
    window = []
    start = time.perf_counter()
    for step in range(args.steps):
        sample = torch.randint(len(idx), (24,), generator=rng)
        c, o = caches["profile"][:, sample].to(device)
        cf, of = caches["features"][:, sample].to(device)
        raw = caches["raw"][sample].to(device)
        metrics = []
        for name, net in model.items():
            value = net(o, of)
            prior = net(c, cf)
            raw_error = (255 * (value - raw)).square().mean()
            model_error = (255 * (value - c)).square().mean()
            identity = (255 * (prior - c)).square().mean()
            loss = (raw_error if name == "raw_target" else model_error) + 0.5 * identity
            metrics.append(torch.stack((loss, raw_error, model_error, identity)))
        values = torch.stack(metrics)
        if not torch.isfinite(values).all():
            raise FloatingPointError(step)
        optimizer.zero_grad(set_to_none=True)
        values[:, 0].sum().backward()
        optimizer.step()
        sched.step()
        window.append(values.detach())
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            row = dict(
                phase="train",
                step=step + 1,
                loss=torch.stack(window).mean(0).tolist(),
                seconds=round(time.perf_counter() - start, 1),
            )
            window.clear()
            with log.open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
            torch.save(
                dict(protocol=protocol, step=step + 1, models=model.state_dict()),
                folder / "next.pt",
            )
            (folder / "next.pt").replace(folder / "last.pt")


if __name__ == "__main__":
    main()
