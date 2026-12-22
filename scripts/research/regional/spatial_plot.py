"""Visualize map reliability on a fixed set of previously saved examples."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from adaptive_plot import style
from spatial_fit import fit_dir
from train import config

from advpur.research.regional import EPS


def maps(root):
    path = root / "maps_primary"
    ds = torch.load(path / "examples.pt", weights_only=True, map_location="cpu")
    table = pd.read_csv(path / "scatter.csv")
    method = table[
        (table.name == "scatter") & (table.view == "pgd") & (table.seed == 9721)
    ]
    subset = method[method["sample"].isin(ds)]
    selected = subset.iloc[(subset.heat_cos - method.heat_cos.median()).abs().argmin()]
    chip = ds[selected["sample"]]
    clean = chip["clean"]["x"]
    fig, axes = plt.subplots(4, 6, figsize=(13.8, 9.5), layout="constrained")
    for j, name in enumerate(
        [
            "灰度输入",
            "干净 RELAX 参考",
            "预测位置 S",
            "注意力",
            "预测幅度 A",
            "实际扰动幅度",
        ]
    ):
        axes[0, j].set_title(name, fontsize=12, pad=8)
    for i, (key, label) in enumerate(
        [
            ("clean", "干净"),
            ("pgd", "PGD-20"),
            ("autoattack", "AutoAttack"),
            ("masked_pgd", "局部衰减 PGD"),
        ]
    ):
        ex = chip[key]
        rms = (
            ((ex["x"] - clean) / EPS).square().reshape(16, 8, 16, 8).mean((1, 3)).sqrt()
        )
        for j, data in enumerate(
            [ex["x"], ex["heat"], ex["scatter"], ex["attention"], ex["amplitude"], rms]
        ):
            ax = axes[i, j]
            img = ax.imshow(
                data.squeeze().numpy(),
                cmap=["gray", "inferno", "inferno", "magma", "viridis", "viridis"][j],
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if not j:
                ax.set_ylabel(label, fontsize=11)
    fig.colorbar(
        img,
        ax=axes[:, 4:],
        shrink=0.75,
        ticks=[0, 0.25, 0.5, 0.75, 1],
        label="相对 8/255 的块内 RMS",
    )
    fig.suptitle(
        f"散射位置与扰动幅度分开估计    /    {selected['sample']}", fontsize=16
    )
    fig.savefig(root / "spatial_maps.png", dpi=155)
    plt.close(fig)
    print(selected["sample"], float(selected.heat_cos), float(method.heat_cos.median()))


def trade(root):
    src = root / "protection/validation"
    df = pd.read_csv(src / "accuracy.csv", index_col="method")
    colors = {
        "pixel": ("#963e39", "像素"),
        "detail": ("#7e62a2", "局部对比"),
        "interval": ("#ed9931", "像素区间"),
        "high_interval": ("#487d92", "对比区间"),
        "variance": ("#343d5b", "局部方差"),
        "joint_pixel": ("#117069", "可疑度与像素区间"),
        "joint_detail": ("#9b8645", "可疑度与对比区间"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["score", "old_pgd10"],
        ["两分类器与两强度综合分", "旧 PGD10 同源分类正确率"],
    ):
        anchor = df.loc["anchor"]
        for name, (color, label) in colors.items():
            sub = df[[k.rsplit("_", 2)[0] == name for k in df.index]]
            ax.scatter(
                sub.asc_cos_pgd10,
                100 * sub[metric],
                s=37,
                color=color,
                label=label,
                alpha=0.85,
            )
        ax.axhline(100 * anchor[metric], lw=1, ls="--", color="#455867", alpha=0.6)
        ax.scatter(
            [anchor.asc_cos_pgd10],
            [100 * anchor[metric]],
            marker="*",
            color="black",
            s=170,
            label="无保护",
            zorder=4,
        )
        ax.set_xlabel("原幅散射响应余弦")
        ax.set_ylabel("验证正确率（%）")
        ax.set_title(title)
        ax.grid(alpha=0.13)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
        fontsize=10,
    )
    fig.suptitle("七类结构修正，413 对验证图与两份共用噪声", fontsize=15)
    fig.savefig(root / "protection.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    style()
    _, root = fit_dir(config())
    maps(root)
    trade(root)
