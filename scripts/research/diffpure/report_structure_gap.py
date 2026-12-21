"""Matched brightness intervention, weight swap diagnostics and a fixed validation case."""

import argparse
import csv
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from probe_trajectory_information import long, rms
from summarize_trajectory_information import write


def controlled(out):
    rows = []
    with (out / "matched.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    for j in range(0, 200, 10):
        name = f"test_{j:03d}.pt"
        data = torch.load(out / name, weights_only=True)
        src = torch.load(
            out.parent / "trajectory_information" / name, weights_only=True
        )
        x = src["views"]["clean"]["x"]
        x2 = (x - 0.25 * long(x)).clamp(0, 1)
        d = 255 * F.avg_pool2d(long(x2 - x), 4)
        dq = data["edits"]["broad"]["response"] - data["routes"]["clean"][:, :1]
        restored = d - dq
        project = lambda v: (v * d).flatten(1).sum(1) / d.flatten(1).square().sum(1)
        for i, sid in enumerate(data["ids"]):
            r = records[j + i]
            assert (
                r["sample"] == sid and abs(float(r["broad"]) - rms(dq)[i].item()) < 1e-4
            )
            rows.append(
                dict(
                    **r,
                    retained=project(restored)[i].item(),
                    gap=project(dq)[i].item(),
                    broad_input=rms(d)[i].item(),
                    broad_output=rms(restored)[i].item(),
                )
            )
    write(out / "control_details.csv", rows)
    return rows


def interval(values, labels):
    rng = np.random.default_rng(81)
    ix = np.concatenate(
        [
            rng.choice(v, size=(5000, len(v)))
            for c in np.unique(labels)
            for v in [np.where(labels == c)[0]]
        ],
        1,
    )
    lo, hi = np.quantile(values[ix].mean(1), [0.025, 0.975])
    return [float(values.mean()), float(lo), float(hi)]


def source(out):
    with (out / "source.csv").open(encoding="utf8") as f:
        table = list(csv.DictReader(f))
    labels = {r["sample"]: int(r["label"]) for r in table}
    ids = sorted(labels)
    assert len(ids) == 100
    stats = []
    for key in sorted(set(r["method"] for r in table)):
        rec = {
            (r["source"], int(r["seed"]), r["sample"]): r
            for r in table
            if r["method"] == key
        }
        for metric in (
            "target",
            "align",
            "hit",
            "raw_hit",
            "direction",
            "remaining",
            "error",
        ):
            old, new = [
                np.array(
                    [[float(rec[src, s, i][metric]) for s in (61, 62, 63)] for i in ids]
                ).mean(1)
                for src in ("old", "new")
            ]
            d, lo, hi = interval(new - old, np.array([labels[i] for i in ids]))
            stats.append(
                dict(
                    method=key,
                    metric=metric,
                    old=old.mean(),
                    new=new.mean(),
                    change=d,
                    lo=lo,
                    hi=hi,
                )
            )
    write(out / "source_summary.csv", stats)


def plot(out, font):
    d = torch.load(out / "source_example.pt", weights_only=True)
    plt.rcParams.update({"font.sans-serif": [font], "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 4, figsize=(11, 9.1))
    fig.subplots_adjust(
        left=0.145, right=0.96, top=0.84, bottom=0.15, wspace=0.08, hspace=0.1
    )
    for ax, title in zip(
        axes[0],
        ["输入亮度（块均值）", "原始响应", "攻击引起的真实变化", "单图模型的估计"],
    ):
        ax.set_title(title, fontsize=12, pad=10)
    for i, title in enumerate(["同一张干净图", "旧权重 PGD-10", "新权重 PGD-10"]):
        axes[i, 0].imshow(d["level"][i], cmap="gray", vmin=0, vmax=0.85)
        axes[i, 0].set_ylabel(
            title, rotation=0, ha="right", va="center", labelpad=10, fontsize=11
        )
        for ax, v in zip(axes[i, 1:], (d["q"][i], d["q"][i] - d["q"][0], d["pred"][i])):
            im = ax.imshow(v, cmap="RdBu_r", vmin=-3, vmax=3, interpolation="bilinear")
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_color("#bcc6d1")
    fig.suptitle(
        "同一张图、同样的攻击设置，只换生成扰动的分类器权重", fontsize=17, y=0.97
    )
    fig.text(
        0.54,
        0.917,
        "验证清单第一张 "
        + d["sid"].split("/")[-1]
        + "，训练种子 61。第三列是离线答案，第四列只看该行输入。",
        ha="center",
        fontsize=11,
    )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.28, 0.09, 0.51, 0.018]),
        orientation="horizontal",
        extend="both",
    )
    fig.text(
        0.54,
        0.022,
        "后三列共用灰度差色标，红色表示偏亮，蓝色表示偏暗。第四列越接近第三列越好。",
        ha="center",
        fontsize=10,
    )
    fig.savefig(out / "example.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--font", default="Microsoft YaHei")
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = ROOT / args.trace / "spatial/structure_gap"
    rows = controlled(out)
    stats = {
        k: interval(
            np.array([float(r[k]) for r in rows]),
            np.array([int(r["label"]) for r in rows]),
        )
        for k in (
            "input_rms",
            "broad",
            "fine",
            "retained",
            "gap",
            "broad_input",
            "broad_output",
        )
    }
    print(stats)
    (out / "control_summary.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )
    source(out)
    plot(out, args.font)
