"""Fit matched contrast references with and without cross-look reliability weights."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset, source_manifest
from advpur.research.diffpure.bias import synthetic
from advpur.research.diffpure.profile_interval import profile
from advpur.research.diffpure.view_reference import (
    ProfileReference,
    reference_features,
    view_precision,
)
from aspect_bias import distance, metadata
from eval_bias import load_models


def adjacent_indices(data):
    raw = Path(source_manifest(data)["raw_root"])
    catalog = defaultdict(list)
    angles = []
    for i, record in enumerate(data.records):
        angle = metadata(record, raw)
        angles.append(angle)
        group = tuple(
            record[k] for k in ("class", "target_serial", "depression_degrees")
        )
        catalog[group].append(i)
    neighbors = list(range(len(data)))
    matched = 0
    for group in catalog.values():
        for i in group:
            candidates = [
                (distance(angles[i], angles[j]), j)
                for j in group
                if data.records[j]["parent_scene"] != data.records[i]["parent_scene"]
            ]
            valid = [(gap, j) for gap, j in candidates if 0.05 <= gap <= 5]
            if valid:
                neighbors[i] = min(valid)[1]
                matched += 1
    return neighbors, matched


@torch.no_grad()
def prepare(data, pairs, anchor, device, seed):
    torch.manual_seed(seed)
    blobs = []
    for first in range(0, len(pairs), 24):
        batch = range(first, min(first + 24, len(pairs)))
        x, adv, _, ids = zip(*(pairs[j] for j in batch))
        clean = torch.stack(x).to(device)
        attack = torch.stack(adv).to(device)
        assert (attack - clean).abs().max() <= 8 / 255 + 2e-6
        sim = synthetic(clean, first // 24)
        triplet = torch.cat((clean, attack, sim))
        corrected = (triplet - 2 * anchor(triplet)).clamp(0, 1)
        pp, feat = reference_features(triplet, corrected)
        blobs.append(
            (
                torch.stack(pp.chunk(3)).cpu(),
                torch.stack(feat.chunk(3)).cpu(),
                profile(clean).cpu(),
            )
        )
        if first % 480 == 0:
            print("training profiles", first + len(batch), flush=True)
    return tuple(
        torch.cat([r[q] for r in blobs], dim=1 if q < 2 else 0) for q in range(3)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    torch.set_num_threads(3)
    seed = 20261223
    dev = torch.device("cuda")
    data = make_dataset(config, "train")
    pairs = PairedDataset(data, ROOT / args.pairs)
    known = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert known["train"] == data.content_sha256 and known["pair_hash"] == pair_hash
    anchor = load_models(root, dev, include_mixed=True)["anchor_mean"]
    assert len(data) == 2334
    out = root / "spatial" / f"view_reference_{args.steps}"
    out.mkdir(exist_ok=False)
    indices, matched = adjacent_indices(data)
    pp, features, truth = prepare(data, pairs, anchor, dev, seed)
    precision = view_precision(truth, truth[indices])
    isolated = torch.tensor([j == i for i, j in enumerate(indices)])
    precision[isolated] = 1
    info = dict(
        seed=seed,
        steps=args.steps,
        n=len(data),
        matched=matched,
        train=data.content_sha256,
        pair_hash=pair_hash,
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        weights="strength and repeatability, comparison with uniform profile MSE",
        angle_interval=[0.05, 5],
        scale=2 / 255,
        batch=32,
        cap=4 / 255,
    )
    (out / "protocol.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    models = torch.nn.ModuleDict(
        {"uniform": ProfileReference(), "multiview": ProfileReference()}
    ).to(dev)
    models["multiview"].load_state_dict(models["uniform"].state_dict())
    opt = torch.optim.AdamW(models.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=0.0001
    )
    started = time.perf_counter()
    log = out / "log.jsonl"
    measurements = []
    for t in range(args.steps):
        ids = torch.randint(len(data), (32,), generator=rng)
        sources = torch.cat(
            (torch.ones(16, dtype=torch.long), torch.full((16,), 2, dtype=torch.long))
        )
        noisy = pp[sources, ids].to(dev)
        cond = features[sources, ids].to(dev)
        clean = pp[0, ids].to(dev)
        clean_cond = features[0, ids].to(dev)
        expected = truth[ids].to(dev)
        weight = precision[ids].to(dev)
        rows = []
        for name, model in models.items():
            weight_ = weight if name == "multiview" else torch.ones_like(weight)
            estimated = model(noisy, cond)
            anchored = model(clean, clean_cond)
            squares = (255 * (estimated - expected)).square()
            weighted = (squares * weight_).sum() / weight_.sum()
            identity = (255 * (anchored - clean)).square().mean()
            rows.append(
                torch.stack((weighted + 0.5 * identity, squares.mean(), identity))
            )
        results = torch.stack(rows)
        if not torch.isfinite(results).all():
            raise FloatingPointError(t)
        opt.zero_grad(set_to_none=True)
        results[:, 0].sum().backward()
        opt.step()
        scheduler.step()
        measurements.append(results.detach())
        if (t + 1) % 100 == 0 or t == 0 or t + 1 == args.steps:
            row = dict(
                step=t + 1,
                loss=torch.stack(measurements).mean(0).tolist(),
                seconds=round(time.perf_counter() - started, 1),
            )
            measurements.clear()
            print(row, flush=True)
            with log.open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            torch.save(
                dict(protocol=info, step=t + 1, models=models.state_dict()),
                out / "next.pt",
            )
            (out / "next.pt").replace(out / "last.pt")


if __name__ == "__main__":
    main()
