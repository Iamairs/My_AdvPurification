"""Fit contrast intervals on cached training pairs and synthetic perturbations."""

import argparse
import json
import torch
from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from advpur.common.data import PairedDataset, make_dataset
from advpur.research.diffpure.profile_interval import BIN_EDGES, profile
from advpur.research.diffpure.bias import synthetic


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    data = make_dataset(config, "train")
    paired = PairedDataset(data, ROOT / args.pairs)
    previous = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert len(paired) == 2334 and pair_hash == previous["pair_hash"]
    assert data.content_sha256 == previous["train"]
    seed = 20261220
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    records = {"cache": [], "synthetic": []}
    for start in range(0, len(paired), 24):
        raw, attacked, _, _ = zip(
            *(paired[k] for k in range(start, min(start + 24, len(paired))))
        )
        clean = torch.stack(raw)
        attack = torch.stack(attacked)
        assert (attack - clean).abs().max() <= 8 / 255 + 2e-6
        sim = synthetic(clean, start // 24)
        obs = profile(torch.cat([attack, sim], 0)) * 255
        delta = (profile(clean) * 255).repeat(2, 1, 1, 1) - obs
        for name, pair in zip(records, torch.stack([obs, delta], 1).chunk(2, dim=0)):
            records[name].append(pair)
    detail = {}
    edges = torch.tensor(BIN_EDGES, dtype=torch.float32)
    for name, data_ in records.items():
        x = torch.cat(data_, dim=0)
        q = []
        for ch in range(2):
            buckets = torch.bucketize(x[:, 0, ch].contiguous(), edges)
            errors = x[:, 1, ch]
            boxes = []
            for bin in range(len(edges) + 1):
                v = errors[buckets == bin]
                if v.numel() < 100:
                    raise ValueError(
                        f"Insufficient observations for {name} contrast channel {ch}, bin {bin}"
                    )
                lo, hi = torch.quantile(v, torch.tensor([0.05, 0.95])).tolist()
                boxes.append([v.numel(), lo, hi])
            q.append(boxes)
        detail[name] = q
    table = [
        [
            [
                min(0.0, *(d[ch][idx][1] for d in detail.values())),
                max(0.0, *(d[ch][idx][2] for d in detail.values())),
            ]
            for idx in range(len(edges) + 1)
        ]
        for ch in range(2)
    ]
    info = dict(
        train=data.content_sha256,
        pair_hash=pair_hash,
        seed=seed,
        n=len(paired),
        units="gray levels",
        edges=list(BIN_EDGES),
        quantiles=[0.05, 0.95],
        table=table,
        source_quantiles=detail,
    )
    path = root / "spatial/profile_interval.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
    print(table)


if __name__ == "__main__":
    main()
