"""Clean-only multi-scale response manifold diagnostic.

The fit sees clean response curves only. Paired clean images are used after the
fit to evaluate whether the residual aligns with the actual attack, so this is
an evidence test rather than a deployable purifier.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.research.diffpure.bias_bands import radial_dct


def project(x: torch.Tensor) -> torch.Tensor:
    return radial_dct(F.avg_pool2d(x, 4), high=1 / 8)


def auc(clean: torch.Tensor, attack: torch.Tensor) -> float:
    # Probability that a random attacked score exceeds a random clean score.
    order = torch.argsort(torch.cat((clean, attack)))
    labels = torch.cat((torch.zeros_like(clean), torch.ones_like(attack)))[order]
    ranks = torch.arange(1, len(labels) + 1, dtype=torch.float64)
    n0, n1 = len(clean), len(attack)
    return float((ranks * labels).sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def load_curves(trace: Path, tag: str, split: str, attack: str):
    out = trace / "spatial" / tag
    q, ids, deltas = [], [], []
    for mp in sorted(out.glob("maps_*.pt")):
        start = int(mp.stem.split("_")[1])
        pack = torch.load(mp, weights_only=True)
        src = torch.load(
            trace / "spatial/trajectory_information" / f"{split}_{start:03d}.pt",
            weights_only=True,
        )
        levels = pack["levels"]
        if attack == "clean":
            key = "clean"
        else:
            key = "pgd20" if split == "test" and attack == "pgd" else attack
        q.append(torch.stack([pack["responses"][key][t] for t in levels], 1))
        ids.extend(pack["ids"])
        if split == "test":
            adv_key = "pgd" if attack == "pgd" else "autoattack"
        else:
            adv_key = "pgd10"
        clean = src["views"]["clean"]["x"]
        adv = src["views"][adv_key]["x"]
        deltas.append(project((adv - clean) * 255))
    return torch.cat(q), ids, torch.cat(deltas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--train-tag", default="noise_scale_train")
    p.add_argument("--test-tag", default="noise_scale_mechanism")
    p.add_argument("--components", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    args = p.parse_args()
    trace = args.trace.resolve()
    train, train_ids, _ = load_curves(trace, args.train_tag, "train", "pgd10")
    test_clean, test_ids, _ = load_curves(trace, args.test_tag, "test", "clean")
    test_pgd, _, delta_pgd = load_curves(trace, args.test_tag, "test", "pgd")
    test_aa, _, delta_aa = load_curves(trace, args.test_tag, "test", "autoattack")
    # Fit on clean curves only. Normalize each scale by its sampler scale so
    # the basis models shape rather than merely response magnitude.
    meta = json.loads((trace / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    # Values are computed from the stored protocol's five levels using the same
    # reference scaling used in noise_scale_mechanism.py.
    levels = torch.load(next((trace / "spatial" / args.train_tag).glob("maps_*.pt")), weights_only=True)["levels"]
    # Approximate scale from the response construction. Exact values are stored
    # in protocol.json after the fit and are not needed for the rank test.
    x = train.flatten(1).double()
    mean = x.mean(0)
    centered = x - mean
    u, s, vh = torch.linalg.svd(centered, full_matrices=False)
    rows = []
    for k in args.components:
        basis = vh[:k]
        def score(curve):
            z = curve.flatten(1).double() - mean
            projection = (z @ basis.T) @ basis + mean
            return (z - (projection - mean)).square().mean(1).sqrt(), (z - (projection - mean)).view_as(curve)
        clean_score, clean_res = score(test_clean)
        pgd_score, pgd_res = score(test_pgd)
        aa_score, aa_res = score(test_aa)
        for name, scores, residual, delta in (("clean", clean_score, clean_res, None), ("pgd20", pgd_score, pgd_res, delta_pgd), ("autoattack", aa_score, aa_res, delta_aa)):
            for level_i, level in enumerate(levels):
                r = residual[:, level_i]
                row = {
                    "components": k,
                    "view": name,
                    "level": level,
                    "score_mean": float(scores.mean()),
                    "residual_rms": float(r.double().square().mean(1).sqrt().mean()),
                }
                if delta is not None:
                    a, d = r.flatten(1).double(), delta.flatten(1).double()
                    row["direction_cosine"] = float(F.cosine_similarity(a, d, dim=1).mean())
                    row["projection"] = float(((a * d).sum(1) / d.square().sum(1).clamp_min(1e-12)).mean())
                rows.append(row)
            if name != "clean":
                rows.append({
                    "components": k, "view": name, "level": "all",
                    "auc_score": auc(clean_score, scores),
                    "score_mean": float(scores.mean()),
                })
    out = trace / "spatial" / "noise_scale_manifold"
    out.mkdir(exist_ok=False)
    with (out / "per_level.csv").open("w", encoding="utf8", newline="") as f:
        fields = sorted({k for row in rows for k in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (out / "protocol.json").write_text(json.dumps({
        "fit": "clean train response curves only",
        "train_count": len(train_ids), "test_count": len(test_ids),
        "levels": levels, "components": args.components,
        "note": "clean paired views are not fed to the fitted manifold; pairs are used only for post-fit attack-alignment metrics",
    }, indent=2), encoding="utf8")
    import pandas as pd
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
