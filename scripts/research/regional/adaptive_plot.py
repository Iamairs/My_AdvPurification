"""Figures for training-only selection and the paired test comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
import pandas as pd
from adaptive_screen import setup
from train import config

COLORS = ["#14695f", "#bf5a24", "#364e8b", "#aa4776"]
MODEL = {"native": "原生先验", "bridge": "配对桥接", "direct": "直接配对"}
NAMES = {
    "fixed": "固定均匀",
    "fixed_attention": "固定注意力",
    "uniform": "动态均匀",
    "attention": "动态注意力",
    "shift": "错位注意力",
    "center": "固定居中",
    "structure": "结构加强",
    "joint": "局部联合",
    "floor_uniform": "有下限的均匀",
    "floor_attention": "有下限的注意力",
}


def style():
    source = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if source.exists():
        fonts.fontManager.addfont(source)
        font = fonts.FontProperties(fname=source).get_name()
    else:
        font = "sans-serif"
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#acbbca",
            "text.color": "#132b3d",
            "axes.labelcolor": "#243b50",
            "axes.titlecolor": "#132b3d",
            "xtick.color": "#3e566b",
            "ytick.color": "#3e566b",
            "legend.frameon": False,
        }
    )


def curves(root):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), layout="constrained")
    rows = []
    for name, color in zip(MODEL, COLORS):
        df = pd.read_csv(root / f"screen_{name}.csv")
        if (
            len(df) != 413 * 40
            or df.duplicated(["sample", "view", "eta", "time"]).any()
        ):
            raise ValueError("Incomplete screen")
        metrics = (
            df.assign(target=df.target == df.label, source=df.source == df.label)
            .groupby(["eta", "view", "time"])[["target", "source"]]
            .sum()
            .reset_index()
        )
        rows.append(metrics.assign(model=name, n=413))
        for i, clf in enumerate(["source", "target"]):
            for j, view in enumerate(["clean", "pgd10"]):
                ax = axes[i, j]
                subset = metrics[
                    (metrics.eta == 0) & (metrics.view == view) & (metrics.time != 1)
                ]
                ax.plot(
                    subset.time,
                    100 * subset[clf] / 413,
                    marker="o",
                    lw=2.2,
                    color=color,
                    ms=4.5,
                    label=MODEL[name],
                )
                ax.set_ylim(0, 104)
                ax.set_xticks([0, 60, 120, 180, 240])
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.grid(axis="y", alpha=0.25)
                ax.set_title(
                    ["11 月分类器", "12 月分类器"][i]
                    + "   /   "
                    + ["干净图", "旧 PGD10"][j]
                )
                if i == 1:
                    ax.set_xlabel("起始时刻（0 为原图）")
                if not j:
                    ax.set_ylabel("正确率（%）")
    axes[0, 0].legend(loc="lower left", ncols=3, fontsize=10)
    fig.suptitle("同一批 413 对验证图，净化强度的取舍随分类器变化", fontsize=16)
    fig.savefig(root / "time_curves.png", dpi=160)
    plt.close(fig)
    pd.concat(rows).to_csv(root / "time_counts.csv", index=False)


def floor_plot(root):
    df = pd.read_csv(root / "floor/select_summary.csv").sort_values("floor")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, key, title in zip(axes, ["old", "new"], ["11 月分类器", "12 月分类器"]):
        for color, tag, label in zip(
            COLORS, ["clean", "half", "pgd10"], ["干净图", "半幅旧扰动", "原幅旧扰动"]
        ):
            ax.plot(
                df.floor,
                df[f"{key}_{tag}"] * 100,
                marker="o",
                color=color,
                label=label,
                lw=2,
                ms=6,
            )
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks(df.floor)
        ax.set_ylabel("正确率（%）")
        ax.set_xlabel("最低平均时刻")
        ax.set_title(title)
        ax.set_ylim(60, 101)
    axes[1].legend(loc="lower left")
    fig.suptitle("动态净化的最低时刻   /   413 对验证图与两份噪声", fontsize=15)
    fig.savefig(root / "floors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    style()
    _, root = setup(config())
    curves(root)
    floor_plot(root)
