"""Measure paired residuals across local brightness levels on saved SDE runs."""

import argparse
import csv
import torch
from advpur.common.config import ROOT
from advpur.research.diffpure.bias import box
from decompose_bias import saved
from eval_bias import load_models


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    root = ROOT / args.trace
    tag = "sde_test_40_10"
    torch.set_num_threads(3)
    models = load_models(root, torch.device("cpu"), include_mixed=True)
    models = {name: models[name] for name in ("mean", "mixed_mean", "anchor_mean")}
    rows = []
    for i in range(0, 100, 10):
        ids, clean, z_clean = saved(root, tag, i, "clean")
        background = box(clean, 9).flatten(1)
        # Equal-sized groups of pixels within each image regardless of absolute brightness.
        quartiles = background.argsort(dim=1, stable=True).split(
            background.shape[1] // 4, dim=1
        )
        for source in ("pgd", "autoattack"):
            other, y, z = saved(root, tag, i, source)
            assert ids == other
            before = box(z.clamp(0, 1) - z_clean.clamp(0, 1), 9).flatten(1)
            for name, estimator in models.items():
                clean_adjusted = (z_clean - 2 * estimator(clean)).clamp(0, 1)
                adjusted = (z - 2 * estimator(y)).clamp(0, 1)
                after = box(adjusted - clean_adjusted, 9).flatten(1)
                clean_edit = (clean_adjusted - z_clean.clamp(0, 1)).flatten(1)
                for q, ix in enumerate(quartiles, 1):
                    values = {}
                    for key, x in [
                        ("before", before),
                        ("after", after),
                        ("clean_edit", clean_edit),
                    ]:
                        values[key] = (
                            x.gather(1, ix)
                            .square()
                            .mean(dim=1)
                            .sqrt()
                            .mul(255)
                            .tolist()
                        )
                    for j, sid in enumerate(ids):
                        rows.append(
                            dict(
                                sample=sid,
                                attack=source,
                                model=name,
                                quartile=q,
                                **{k: v[j] for k, v in values.items()},
                            )
                        )
    with (root / "spatial" / "brightness.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
