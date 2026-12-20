"""Plot the trade-off between fixed-input accuracy and geometric fidelity."""

import argparse
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from advpur.common.config import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    folder = ROOT / args.trace / "spatial/step_geometry_test_154_12"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained", sharex=True)
    names = ("干净输入", "PGD-20", "AutoAttack")
    methods = [
        ("base", "原生 DDIM", "#53627d", "o"),
        ("post", "扩散后校正", "#3d7f48", "s"),
        ("lowband", "逐步校正：仅平缓差异", "#98692d", "^"),
        ("geometry", "逐步校正：加亮暗监督", "#b33d3d", "D"),
    ]
    for ax, source, title in zip(axes, ("clean", "pgd", "autoattack"), names):
        for mode, label, color, marker in methods:
            d = summary[source][mode]
            ax.scatter(
                d["own_dark"],
                d["correct"],
                color=color,
                marker=marker,
                s=66,
                label=label,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xlabel("与原始干净图的暗区分布相似度")
        ax.set_xlim(0.912, 0.956)
        ax.grid(alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("认对张数 / 120")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9
    )
    fig.suptitle("同批输入与相同扩散步数下的结构与分类表现", fontsize=13)
    fig.savefig(folder / "geometry_accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
