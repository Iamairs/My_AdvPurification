"""Offline location, time and classification effects for the two frozen endpoints."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adaptive_plot import style
from adaptive_screen import setup
from train import config

LABELS = {
    "bright": "亮点",
    "edge": "边缘",
    "dark": "暗区",
    "weak": "次亮区",
    "background": "其余背景",
}
COLORS = {"near": "#126965", "far": "#c9682b"}


def plot(root):
    vals = pd.read_csv(root / "proximity/contributions.csv")
    quality = pd.read_csv(root / "allocation_split.csv")
    delta = quality[quality.view == "pgd"].set_index(["region", "part"])
    table = vals[(vals.width == 1) & (vals.view == "all")].set_index(["region", "part"])
    n = 2225
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 5.1),
        layout="constrained",
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1.25, 1.6]},
    )
    y = np.arange(len(LABELS))
    for part, direction in [("near", -1), ("far", 1)]:
        values = table.xs(part, level=1).loc[list(LABELS)]
        times = delta.xs(part, level=1).loc[list(LABELS)]
        np.testing.assert_allclose(values.area_percent, 100 * times.area, atol=0.0001)
        pos = y + 0.16 * direction
        color = COLORS[part]
        for iy, v in zip(pos, values.area_percent, strict=True):
            axes[0].text(
                0.50,
                iy,
                f"{v:.2f}%",
                color=color,
                ha="center",
                va="center",
                fontsize=11,
            )
        axes[1].barh(pos, times.delta, height=0.24, color=color, alpha=0.92)
        a = values.equivalent_images
        lo = values.lo30 * n / 100
        hi = values.hi30 * n / 100
        axes[2].errorbar(
            a,
            pos,
            xerr=[(a - lo).abs(), (hi - a).abs()],
            fmt="o",
            lw=1.8,
            color=color,
            capsize=3.5,
            label="散射点 16 像素内" if part == "near" else "其余区域",
        )
    axes[0].set_yticks(y, list(LABELS.values()))
    axes[0].invert_yaxis()
    axes[0].set_xticks([])
    axes[0].set_xlim(0, 1)
    axes[0].set_title("图像面积")
    axes[1].set_title("PGD 平均时刻变化")
    axes[2].set_title("三路全对贡献与 95% 区间")
    axes[2].set_xlabel("净增等效张数")
    axes[1].set_xlabel("相对均匀方案的时刻差")
    for j, ax in enumerate(axes):
        for i in range(4):
            ax.axhline(i + 0.5, color="#d3dee4", lw=0.7)
        if j:
            ax.axvline(0, color="#92a4af", lw=1)
        else:
            ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
    fig.suptitle(
        "注意力如何改变五类区域的净化强度与分类结果   /   2,225 张复核图", fontsize=15
    )
    fig.legend(
        *axes[2].get_legend_handles_labels(), loc="outside lower center", ncols=2
    )
    fig.savefig(root / "allocation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    style()
    _, base = setup(config())
    plot(base / "attribution")
