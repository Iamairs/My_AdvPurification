"""Show the estimated correction and the actual paired residual on two examples."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from advpur.common.config import ROOT
from advpur.research.diffpure.bias import box
from decompose_bias import saved
from eval_bias import load_models


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace
    tag = "sde_test_40_10"
    example_type = "pgd"
    out = root / "spatial"
    with (out / tag / "pred.csv").open(encoding="utf8") as source:
        rows = [row for row in csv.DictReader(source) if row["source"] == example_type]
    wins = [
        i for i, row in enumerate(rows) if row["base"] != row["label"] == row["mean_2"]
    ]
    misses = [
        i for i, row in enumerate(rows) if row["base"] != row["label"] != row["mean_2"]
    ]
    # Fix selection order. Prefer the same class so geometry is comparable.
    win, miss = next(
        (i, j) for i in wins for j in misses if rows[i]["label"] == rows[j]["label"]
    )
    torch.set_num_threads(2)
    estimator = load_models(root, torch.device("cpu"))["mean"]
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.0), layout="constrained")
    titles = [
        "原始干净图",
        "净化后受扰图",
        "对照下的实际残留",
        "净化时减去的量",
        "校正后的受扰图",
        "校正后两路残留",
    ]
    im = None
    for index, status, axrow in zip([win, miss], ["纠正判错", "仍然判错"], axes):
        start = index // 10 * 10
        j = index % 10
        ids, x, zclean = saved(root, tag, start, "clean")
        other, y, zadv = saved(root, tag, start, example_type)
        assert ids == other and rows[index]["sample"] == ids[j]
        clean = zclean[j : j + 1]
        adv = zadv[j : j + 1]
        delta = 2 * estimator(y[j : j + 1])
        estimate = (adv - delta).clamp(0, 1)
        calibrated_clean = (clean - 2 * estimator(x[j : j + 1])).clamp(0, 1)
        images = (
            x[j : j + 1],
            adv,
            box(adv - clean, 9),
            delta,
            estimate,
            box(estimate - calibrated_clean, 9),
        )
        for k, (ax, title, arr) in enumerate(zip(axrow, titles, images)):
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if k in (2, 3, 5):
                im = ax.imshow(
                    arr.squeeze().numpy() * 255, cmap="RdBu_r", vmin=-6, vmax=6
                )
            else:
                ax.imshow(arr.squeeze().numpy(), cmap="gray", vmin=0, vmax=0.85)
        axrow[0].set_ylabel(f"{status}\n{Path(ids[j]).stem}", fontsize=9)
    fig.colorbar(im, ax=axes[:, -1], label="灰度级", shrink=0.86)
    fig.savefig(out / "correction.png", dpi=140)
    (out / "examples.txt").write_text(
        "\n".join(rows[i]["sample"] for i in [win, miss]), encoding="utf8"
    )


if __name__ == "__main__":
    main()
