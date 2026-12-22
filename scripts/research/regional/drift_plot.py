"""Show the transfer gap in global response and within-chip feature localization."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from adaptive_plot import COLORS, style
from adaptive_screen import setup as adaptive_setup
from adaptive_stats import bootstrap
from drift_fit import setup
from study import record
from train import config

from advpur.common.artifacts import file_hash


def intervals(values, angles, root):
    table = []
    for view in ("pgd", "autoattack"):
        v = values[values.view == view]
        scores = v.pivot(index="sample", columns="method", values="corr").dropna()
        names = ["direct", "distance", "anomaly", "attention", "support", "amplitude"]
        delta = scores[names].copy()
        for k in names[1:]:
            delta["direct - " + k] = scores.direct - scores[k]
        az = angles.loc[scores.index]
        ci = bootstrap(delta.to_numpy(), az["class"], np.floor(az.az / 30))
        for k, (lo, hi) in zip(delta, ci, strict=True):
            table.append(
                [
                    view,
                    k,
                    len(az),
                    delta[k].mean(),
                    delta[k].median(),
                    (delta[k] > 0).mean(),
                    lo,
                    hi,
                ]
            )
    df = pd.DataFrame(
        table, columns=["view", "method", "n", "mean", "median", "positive", "lo", "hi"]
    )
    df.to_csv(root / "correlation_intervals.csv", index=False)
    print(
        df[df.method.isin(["direct", "direct - distance", "direct - support"])]
        .round(4)
        .to_string(index=False)
    )


def audit_plot(root):
    val = pd.read_csv(root / "validation/summary.csv")
    test = pd.read_csv(root / "primary/summary.csv")
    names = ["验证旧 PGD10", "复核 PGD", "复核 AA"]
    keys = ["pgd10", "pgd", "autoattack"]
    df = pd.concat([val, test])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    acts = (
        df[df.view.isin(keys)]
        .pivot(index="view", columns="method", values="corr")
        .loc[keys]
    )
    x = np.arange(len(keys))
    for i, (k, name) in enumerate(
        [
            ("direct", "预测偏移"),
            ("distance", "方向差"),
            ("support", "范围估计"),
            ("attention", "注意力"),
        ]
    ):
        axes[0].bar(
            x + (i - 1.5) * 0.18, acts[k], width=0.17, color=COLORS[i], label=name
        )
    axes[0].axhline(0, color="#788e99", lw=0.8)
    axes[0].set_title("单图内能否找对相对偏移大的位置")
    axes[0].set_ylabel("与真实特征偏移的图内相关")
    axes[0].set_xticks(x, names)
    axes[0].set_ylim(-0.57, 0.72)
    axes[0].legend(
        ncol=4, loc="upper left", fontsize=9, columnspacing=0.75, handlelength=1.3
    )
    gkeys = ["clean", "pgd10", "clean", "pgd", "autoattack"]
    vals = pd.concat(
        [
            data[(data.view == k) & (data.method == "direct")]
            for k, data in zip(gkeys, [val, val, test, test, test], strict=True)
        ]
    )
    labels = ["验证干净", "验证旧 PGD10", "复核干净", "复核 PGD", "复核 AA"]
    t = np.arange(len(labels))
    for i, (k, name) in enumerate(
        [("target_mean", "真实特征偏移"), ("level", "预测偏移")]
    ):
        y = vals[k]
        rects = axes[1].bar(
            t + (i - 0.5) * 0.35, y, width=0.34, label=name, color=COLORS[1 - i]
        )
        axes[1].bar_label(rects, fmt="%.3f", padding=4, fontsize=9)
    axes[1].axvline(1.5, color="#adbcc1", lw=1, ls="--")
    axes[1].set_xticks(t, labels, rotation=20, ha="right")
    axes[1].set_title("换来源后整图预测均值偏低")
    axes[1].set_ylabel("整图平均分")
    axes[1].set_ylim(0, 0.47)
    axes[1].legend(loc="upper left", fontsize=10)
    for ax in axes:
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    fig.savefig(root / "transfer.png", dpi=165)
    plt.close(fig)


def maps(root, values):
    path = root / "primary/examples.pt"
    archive = torch.load(path, map_location="cpu", weights_only=True)
    selected = values[(values.view == "pgd") & (values.method == "direct")].set_index(
        "sample"
    )
    center = selected["corr"].median()
    subset = selected.loc[list(archive)]["corr"]
    key = (subset - center).abs().idxmin()
    row = archive[key]
    views = ["clean", "pgd", "autoattack"]
    labels = ["干净", "PGD", "AA"]
    cols = [
        ("input", "观测灰度", "gray", 1),
        ("attention", "注意力", "magma", 1),
        ("direct", "预测偏移", "viridis", 0.15),
        ("truth", "真实偏移", "viridis", 0.60),
        ("rms", "真实灰度 RMS", "plasma", 8 / 255),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(12, 7.5), layout="constrained")
    for j, (k, title, cmap, vmax) in enumerate(cols):
        for i, (view, name) in enumerate(zip(views, labels, strict=True)):
            ax = axes[i, j]
            values = row[view][k][0].numpy()
            im = ax.imshow(
                values * (255 if k == "rms" else 1),
                cmap=cmap,
                vmin=0,
                vmax=vmax * (255 if k == "rms" else 1),
                interpolation="nearest",
            )
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(name)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.colorbar(
            im, ax=axes[:, j], location="bottom", fraction=0.045, aspect=25, shrink=0.88
        )
    fig.suptitle(
        "同一切片的区域证据    /    " + key + "    /    右两列只用于评价，各列独立色标",
        fontsize=14,
    )
    fig.savefig(root / "maps.png", dpi=153)
    plt.close(fig)
    record(
        root / "sample.json",
        {
            "sample": key,
            "median": float(center),
            "sample_corr": float(subset[key]),
            "n_saved": len(archive),
            "archive": file_hash(path),
        },
    )


if __name__ == "__main__":
    style()
    cfg = config()
    _, root = setup(cfg)
    _, common = adaptive_setup(cfg)
    angles = pd.read_csv(common / "azimuths.csv", index_col="sample")
    values = pd.read_csv(root / "primary/metrics.csv")
    intervals(values, angles, root)
    maps(root, values)
    audit_plot(root)
