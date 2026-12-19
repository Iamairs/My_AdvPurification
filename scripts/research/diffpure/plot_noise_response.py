"""Summarize paired_trace_v1/noise_response. Group by original final PGD classification."""

import sys
from collections import Counter
import csv, numpy as np
from pathlib import Path

p = Path(sys.argv[1])
r = list(csv.DictReader(open(p / "response.csv")))


def arr(key, t=120):
    return np.array([float(x[key]) for x in r if int(x["level"]) == t])


g = np.array([x["group"] for x in r if x["level"] == "120"])
cls = np.array([x["sample"].split("/")[1] for x in r if x["level"] == "120"])
ok = g == "success"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

levels = [1, 10, 20, 40, 60, 80, 100, 120]
assert len(r) == 800 and ok.sum() == 62
for t in levels:
    assert [x["sample"] for x in r if int(x["level"]) == t] == [
        x["sample"] for x in r if x["level"] == "120"
    ]
with (p / "summary.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["level", "group", "n", "metric", "median", "mean"])
    for t in levels:
        for mask, group in zip(
            (ok, ~ok, g == "never", g == "transient"),
            ("success", "failure", "never", "transient"),
        ):
            for k in [
                "projection",
                "cosine",
                "relative_norm",
                "orthogonal",
                "remaining",
            ] + (
                [
                    "final_projection",
                    "shuffle_projection",
                    "shuffle_cosine",
                    "shuffle_changed",
                    "shuffle_input_correct",
                ]
                if t == 120
                else []
            ):
                v = arr(k, t)[mask]
                w.writerow([t, group, len(v), k, np.median(v), v.mean()])
print(
    "clean,parallel,orthogonal",
    Counter(
        zip(
            *[
                arr(k)[~ok].astype(int).tolist()
                for k in ["clean_end", "parallel_only", "orthogonal_only"]
            ]
        )
    ),
)
for mask in [ok, ~ok, np.ones_like(ok)]:
    print(
        mask.sum(),
        arr("shuffle_input_correct")[mask].sum(),
        *[
            round(float(np.median(arr(k)[mask])), 4)
            for k in (
                "shuffle_changed",
                "shuffle_projection",
                "shuffle_cosine",
                "shuffle_remaining",
            )
        ],
    )
names = np.unique(cls)
for k in ["projection", "cosine", "remaining", "orthogonal"]:
    z = arr(k)
    q = ok.astype(float)
    for name in names:
        i = cls == name
        q[i] -= ok[i].mean()
    print(k, z[ok].mean() - z[~ok].mean(), z @ q / (q @ q))
plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    }
)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
pos = np.arange(len(names))
for mask, title, color, off in [
    (ok, "最终成功 62 张", "#087c74", -0.13),
    (~ok, "最终失败 38 张", "#c35022", 0.13),
]:
    ax.plot(
        levels,
        [np.median(arr("projection", t)[mask]) * 100 for t in levels],
        label=title,
        color=color,
        marker="o",
    )
    for j, name in enumerate(names):
        z = arr("projection")[mask & (cls == name)] * 100
        if len(z):
            bx.scatter(
                z, [j + off] * len(z), s=16, color=color, alpha=0.28, edgecolors="none"
            )
            bx.scatter(z.mean(), j + off, marker="|", s=105, color=color, lw=2.5)
ax.set(
    xlabel="独立前向加噪档位",
    ylabel="沿真实扰动方向抵消的比例（%，中位数）",
    xticks=[1, 20, 40, 60, 80, 100, 120],
)
ax.set_title("相同样本在不同加噪强度下的单步预测", loc="left")
ax.legend(frameon=False)
bx.set(yticks=pos, yticklabels=names, xlabel="每个点为一张图，竖线为该组均值（%）")
bx.invert_yaxis()
bx.set_title("120 档下同类别的成功与失败样本", loc="left")
for a in (ax, bx):
    a.grid(axis="y", alpha=0.2)
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(p / "groups.png", dpi=145)
maps = torch.load(p / "first_maps.pt", weights_only=True)
fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), layout="constrained")
for i, mask in enumerate([ok, ~ok]):
    pool = np.where(mask & (cls == "BTR60"))[0]
    idx = pool[
        np.argmin(abs(arr("projection")[pool] - np.median(arr("projection")[pool])))
    ]
    for j, title in enumerate(
        ["干净图", "实际 PGD 扰动", "预测噪声差换算后", "未抵消的差异"]
    ):
        ax = axes[i, j]
        ax.imshow(
            maps[idx, j],
            cmap="RdBu_r" if j else "gray",
            vmin=-8 / 255 if j else 0,
            vmax=8 / 255 if j else 1,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_title(title)
        if j == 0:
            ax.set_ylabel(
                ("最终成功" if i == 0 else "最终失败")
                + " / "
                + Path(r[idx * 8]["sample"]).stem
            )
fig.savefig(p / "maps.png", dpi=130)
