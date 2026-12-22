"""Forest plot of the post-clipping, equal per-image RMS comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from adaptive_plot import style
from train import config
from vp_select import check_files

from advpur.common.config import resolve_path


def main():
    cfg = config()["detail"]
    root = resolve_path(cfg["output"]) / cfg["parent"] / "primary"
    src = root / "summary"
    check_files(src, ["accuracy.csv", "paired.csv"])
    counts = pd.read_csv(src / "accuracy.csv", index_col="method")
    df = pd.read_csv(src / "paired.csv")
    tab = df[(df.method == "joint") & (df.view == "all")].set_index("ref")
    names = {
        "uniform": "全图增强",
        "local": "只用 A",
        "scatter": "只用 S",
        "rotate_a": "仅旋转 A",
        "shift_a": "仅平移 A",
        "rotate_s": "仅旋转 S",
        "bright": "亮度替代 S",
        "focus": "注意力替代 A",
    }
    if (tab.n != 2225).any() or (tab.seeds != 3).any():
        raise ValueError("Expected the three complete primary seeds")
    style()
    fig, ax = plt.subplots(figsize=(9.25, 4.95))
    fig.subplots_adjust(top=0.785, bottom=0.176, left=0.248, right=0.72)
    fig.text(
        0.027, 0.931, "局部可疑度放对位置，有多少额外收益？", fontsize=16, weight="bold"
    )
    fig.text(
        0.027,
        0.862,
        f"联合增强三路全对 {counts.loc['joint', 'all']:.2f}%    ·    下图为联合方案减去每个对照，单位为百分点",
        color="#435870",
    )
    ax.axvline(0, color="#435870", ls="--", lw=1, zorder=2)
    for j, (key, label) in enumerate(names.items()):
        if j % 2 == 0:
            ax.axhspan(j - 0.46, j + 0.46, color="#f3f6f9", zorder=0)
        row = tab.loc[key]
        c = "#14695f" if row.lo_30 > 0 else "#b95423" if row.hi_30 < 0 else "#61788f"
        ax.plot([row.lo_30, row.hi_30], [j, j], lw=2, color=c, solid_capstyle="round")
        ax.scatter(row.delta_pp, j, c=c, s=37, zorder=3)
        ax.text(
            1.03,
            j,
            f"{row.delta_pp:+.2f}   [{row.lo_30:+.2f}, {row.hi_30:+.2f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
        )
    ax.set_yticks(
        list(range(len(names))),
        [f"{v}   {counts.loc[k, 'all']:.2f}%" for k, v in names.items()],
    )
    ax.tick_params(axis="y", length=0, pad=12)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    fig.text(
        0.027,
        0.045,
        "2,225 张 × 3 个噪声场，先按原图汇总。区间为按类别和 30° 方位分组的配对 95% 区间。",
        fontsize=10,
        color="#455b72",
    )
    fig.savefig(root / "comparisons.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
