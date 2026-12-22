"""Class-specific recovery, context-only probes and matched peripheral substitution."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adaptive_plot import COLORS, style
from context_probe import setup
from train import config

from advpur.common.artifacts import file_hash


def verified(folder, name):
    path = folder / f"{name}.csv"
    if (
        f"{file_hash(path)}  {path.name}"
        not in (folder / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    ):
        raise ValueError("Wrong summary source")
    return pd.read_csv(path)


def classes(root):
    rows = verified(root / "errors", "accuracy")
    n = rows[rows.method == "attention"].set_index("class").n
    pivot = 100 * rows.pivot(index="class", columns="method", values="all")
    delta = (pivot.attention - pivot.uniform).sort_values(ascending=True)
    scores = pivot.loc[delta.index]
    y = np.arange(len(delta))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.6, 5.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.55, 1]},
    )
    a, b = axes
    for i, (k, name) in enumerate(
        [
            ("uniform", "9 次均匀"),
            ("attention", "9 次注意力"),
            ("vp120", "历史 120 步桥接"),
        ]
    ):
        a.scatter(
            scores[k],
            y,
            label=name,
            marker=["s", "o", "D"][i],
            s=[46, 36, 25][i],
            color=COLORS[i],
            zorder=5 - i,
        )
    for j, (_, r) in enumerate(scores.iterrows()):
        a.plot([r.uniform, r.attention], [j, j], color="#bbc2cc", lw=3, zorder=1)
    a.set_yticks(y, [f"{k}   ({n[k]})" for k in delta.index])
    a.set_xlim(-3, 104)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=10)
    a.set_xlabel("三路全对率（%）")
    a.set_title("同一批图，各类别难度差别很大")
    b.barh(
        y,
        delta,
        color=[
            COLORS[0] if k in ("BMP2", "BTR60", "BTR70", "T72") else COLORS[1]
            for k in delta.index
        ],
        height=0.62,
    )
    b.set_yticks(y, delta.index)
    b.set_xlabel("百分点")
    b.set_title("在九次采样内，注意力相对均匀的净增")
    for j, v in enumerate(delta):
        b.text(v + 0.23, j, f"{v:+.2f}", va="center", fontsize=10)
    b.set_xlim(0, 13.75)
    b.text(
        0.5,
        -0.19,
        "绿色为原片 128×128 的四类，橙色为其余六类",
        transform=b.transAxes,
        ha="center",
        fontsize=10,
    )
    for ax in axes:
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(
        "2,225 张固定复核图   /   九次采样为三种子平均，历史桥接为单种子", fontsize=14
    )
    fig.savefig(root / "classes.png", dpi=165)
    plt.close(fig)


def swaps(root):
    df = verified(root / "swap/test", "pred")
    matched = (
        df.assign(center=df.pred == df.label)
        .groupby(["sample", "part", "match"])
        .center.mean()
        .unstack("match")
        .dropna()
    )
    if len(matched) != 1210 * 4:
        raise ValueError("Unexpected number of fully matched swaps")
    df = matched.groupby("part").mean()
    df.to_csv(root / "paired_centers.csv")
    table = verified(root / "probe", "summary")
    table = table.query("method=='input' and split=='test' and task=='ten'")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    a, b = axes
    data = (
        table.pivot(index="feature", columns="region", values="mean").loc[
            ["levels", "standardized", "full"]
        ]
        * 100
    )
    ix = np.arange(3)
    for j, (k, label) in enumerate([("corner", "四个角"), ("center", "中心")]):
        p = a.bar(ix + (j - 0.5) * 0.34, data[k], 0.34, label=label, color=COLORS[j])
        a.bar_label(p, fmt="%.1f", padding=2, fontsize=10)
    a.set_xticks(ix, ["灰度统计", "标准化纹理", "两者联合"])
    a.set_ylabel("十类准确率（%）")
    a.set_title("等面积区域能提供多少分类信息")
    a.set_ylim(0, 85)
    a.legend(ncols=2, loc="upper left")
    for j, (k, label) in enumerate(
        [
            ("same_class", "同类"),
            ("same_size", "不同类同尺寸"),
            ("other_size", "不同尺寸"),
        ]
    ):
        sub = df.loc[["disk_24", "disk_36", "disk_48", "corners"], k]
        b.plot(
            np.arange(4),
            100 * sub,
            label=label,
            marker="o",
            color=COLORS[j],
            lw=2,
        )
    b.set_xticks(np.arange(4), ["半径 24", "半径 36", "半径 48", "只换四角"])
    b.set_ylabel("ResNet-18 仍认对中心类别的比例（%）")
    b.set_xlabel("保留的中心范围或替换范围")
    b.set_title("交换外围后，原分类器如何判断（1,210 张）")
    b.set_ylim(0, 105)
    b.legend(loc="lower right", fontsize=10)
    for ax in axes:
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
    fig.suptitle(
        "干净灰度图的外围对照   /   左为独立线性模型，右为原始分类器的离线干预",
        fontsize=14,
    )
    fig.savefig(root / "swap.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    style()
    _, root, _, _ = setup(config())
    classes(root)
    if (root / "swap/test/SHA256SUMS").exists():
        swaps(root)
