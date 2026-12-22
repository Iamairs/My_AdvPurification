"""Paired examples showing why a fixed region of repair is insufficient."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from adaptive_plot import COLORS, style
from context_plot import verified
from context_probe import setup
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.research.regional.context import center_mask


def main():
    torch.set_num_threads(2)
    style()
    s, root, primary, meta = setup(config())
    df = verified(root / "same_id", "pred")
    rows = df.query(
        "method=='attention' and reference=='paired' and part=='disk_36' and view=='pgd' and clean==1 and base==0 and inner!=outer"
    ).copy()
    rows["class"] = rows["sample"].str.split("/").str[1]
    tab = pd.crosstab(rows["class"], rows.inner)
    # Show both directions within the same class, using the largest smaller group.
    cls = tab.min(axis=1).idxmax()
    rows = rows[rows["class"] == cls]
    source = meta["ids"]
    arrays = [
        np.load(
            existing_image(primary, s["seed"], v, "attention"),
            allow_pickle=False,
            mmap_mode="r",
        )
        for v in ("clean", "pgd")
    ]
    index = pd.Index(source).get_indexer(rows["sample"])
    if (index < 0).any():
        raise ValueError("Unknown sample")
    rows["rms"] = (
        255 * ((arrays[0][index] - arrays[1][index]) ** 2).mean(axis=(1, 2, 3)) ** 0.5
    )
    mask = center_mask(torch.empty(1, 1, 128, 128), 36, s["transition"])
    fig, axes = plt.subplots(2, 5, figsize=(13.4, 6.45))
    fig.subplots_adjust(
        top=0.825, bottom=0.14, hspace=0.32, wspace=0.06, left=0.035, right=0.975
    )
    titles = [
        "净化后的 PGD 输入",
        "同图干净净化结果",
        "只还原中心",
        "只还原外围",
        "两种净化结果的绝对差",
    ]
    chosen = []
    for j, k in enumerate((1, 0)):
        set1 = rows[rows.inner == k]
        row = set1.loc[(set1.rms - set1.rms.median()).abs().idxmin()]
        pos = source.index(row["sample"])
        r, z = [torch.tensor(a[pos, 0]) for a in arrays]
        inner = torch.lerp(z, r, mask)
        outer = torch.lerp(r, z, mask)
        delta = (z - r).abs()
        chosen.append(
            {
                "sample": row["sample"],
                "n": len(set1),
                "subgroup_median": float(set1.rms.median()),
                "rms": float(row.rms),
                "inner_correct": bool(k),
                "outer_correct": bool(1 - k),
            }
        )
        for i, (ax, values, success) in enumerate(
            zip(
                axes[j],
                [z, r, inner, outer, delta],
                [0, 1, k, 1 - k, None],
                strict=True,
            )
        ):
            ax.imshow(
                values,
                cmap="gray" if i < 4 else "inferno",
                vmin=0,
                vmax=1 if i < 4 else 0.35,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_title(titles[i], fontsize=12)
            if success is not None:
                label = "认对" if success else "仍判错"
                if i == 0:
                    label = row["sample"].split("/")[-1].removesuffix(".png") + "　判错"
                ax.set_xlabel(label, color=COLORS[0 if success else 1], labelpad=6)
            else:
                ax.add_patch(
                    plt.Circle(
                        (63.5, 63.5), 36, fill=False, color="white", lw=1, alpha=0.9
                    )
                )
                ax.set_xlabel("白圈半径 36 像素", labelpad=6)
    fig.suptitle(
        f"同一类别 {cls} 的两张图，修复中心和外围的作用相反", fontsize=16, y=0.972
    )
    fig.text(
        0.5,
        0.036,
        "固定 PGD-20，首种子 8741。参考图只用于离线分析。前四列灰度范围 0 至 1，差值列显示 0 至 0.35。",
        ha="center",
        fontsize=10,
    )
    fig.savefig(root / "restore.png", dpi=165)
    plt.close(fig)
    record(
        root / "restore_examples.json",
        {
            "seed": s["seed"],
            "view": "pgd",
            "part": "disk_36",
            "chosen": chosen,
            "counts_by_label": {
                name: {"inner_only": int(group[1]), "outer_only": int(group[0])}
                for name, group in tab.iterrows()
            },
        },
    )
    print(chosen)


if __name__ == "__main__":
    main()
