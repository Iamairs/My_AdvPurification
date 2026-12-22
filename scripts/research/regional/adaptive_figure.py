"""Paired effects, visual successes/failures and nuisance-gate diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_plot import COLORS, style
from adaptive_protocol import read
from adaptive_report import LOGITS
from adaptive_screen import setup
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.research.regional.policies import priorities, times


def effects(path):
    df = pd.read_csv(path / "summary/single_paired.csv")
    comparisons = [
        ("uniform", "fixed"),
        ("attention", "uniform"),
        ("attention", "shift"),
        ("attention", "center"),
        ("joint", "uniform"),
        ("floor_attention", "floor_uniform"),
        ("floor_attention", "attention"),
    ]
    title = [
        "全图门控减固定",
        "注意力减动态均匀",
        "注意力减错位",
        "注意力减居中",
        "联合减动态均匀",
        "下限 90 注意力减均匀",
        "注意力下限 90 减 1",
    ]
    y = np.arange(len(title))
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 5.1), layout="constrained", sharey=True
    )
    for ax, view, name, color in zip(
        axes, ["clean", "all"], ["干净正确率差值", "三路全对差值"], COLORS
    ):
        z = df[df.view == view].set_index(["method", "ref"]).loc[comparisons]
        ax.axvline(0, lw=1.1, color="#97a9bb")
        x = z.delta_pp.to_numpy()
        ax.errorbar(
            x,
            y,
            xerr=[x - z.lo_30, z.hi_30 - x],
            fmt="o",
            lw=2,
            color=color,
            capsize=4,
            ms=6,
        )
        ax.set_yticks(y, title)
        for j, xx in enumerate(x):
            ax.annotate(
                f"{xx:+.2f}",
                (xx, j),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
        ax.set_xlabel("百分点")
        ax.set_title(name)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylim(len(title) - 0.6, -0.7)
    fig.suptitle(
        "空间分配与全图强度的配对比较    /    三个种子，30° 方位分组 95% 区间",
        fontsize=15,
    )
    fig.savefig(path / "effects.png", dpi=165)
    plt.close(fig)


def gate_plot(root):
    df = pd.read_csv(root / "gate_audit/values.csv")
    names = {
        "clean": "干净",
        "clean_contrast": "对比度",
        "clean_dither": "量化抖动",
        "clean_gaussian_2": "高斯 2/255",
        "clean_gaussian_4": "高斯 4/255",
        "clean_bicubic": "缩小再还原",
        "pgd4": "PGD 4/255",
        "autoattack4": "AA 4/255",
        "pgd": "PGD 8/255",
        "autoattack": "AA 8/255",
        "fgsm4": "FGSM 4/255",
        "fgsm8": "FGSM 8/255",
        "bim4": "BIM 4/255",
        "bim8": "BIM 8/255",
        "cw": "CW",
        "deepfool": "DeepFool",
    }
    df = df[df.model == 9590]
    fig, ax = plt.subplots(figsize=(10.2, 7.6), layout="constrained")
    for i, k in enumerate(names):
        col = df[df.view == k].gate
        q = col.quantile([0.05, 0.5, 0.95]).to_numpy()
        color = COLORS[0 if i < 6 else 1 if i < 14 else 2]
        ax.plot([q[0], q[2]], [i, i], lw=3.2, color=color, alpha=0.6)
        ax.scatter(q[1], i, marker="o", color=color, s=35)
        ax.text(
            1.05,
            i,
            f"{100 * (col > 0.5).mean():.2f}%",
            ha="left",
            va="center",
            color=color,
        )
    ax.axvline(0.5, ls="--", lw=1, color="#444")
    ax.set_xlim(-0.02, 1.22)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_ylim(len(names) - 0.4, -1.0)
    ax.text(1.05, -0.68, "超过 0.5", va="center", fontsize=10)
    ax.grid(axis="y", alpha=0.13)
    ax.set_xlabel("纹理门控 g    /    圆点为中位数，线段为第 5 至 95 百分位")
    ax.set_title("同一个全图门控对不同输入的反应    /    2,225 张复核图")
    fig.savefig(root / "gate_audit/response.png", dpi=165)
    plt.close(fig)


def choose_examples(sub, seed):
    frame = pd.read_csv(sub / f"pred_{seed}.csv")
    values = frame[frame.method.isin(["attention", "uniform"])].copy()
    logits = values[LOGITS].to_numpy(copy=True)
    label = values.label.to_numpy()
    target = logits[np.arange(len(label)), label]
    logits[np.arange(len(label)), label] = -np.inf
    values["margin"] = target - logits.max(1)
    obs = values.pivot(index="sample", columns=["view", "method"], values="correct")
    full = obs.T.groupby(level="method").min().T
    raw = values[values.view == "pgd"].pivot(
        index="sample", columns="method", values="margin"
    )
    diff = raw.attention - raw.uniform
    chosen = []
    for direction in (1, -1):
        selected = (full.attention - full.uniform == direction) & (
            obs["pgd", "attention"] - obs["pgd", "uniform"] == direction
        )
        valid = diff[selected]
        if valid.empty:
            raise ValueError("No representative success or failure")
        key = (valid - valid.median()).abs().idxmin()
        chosen.append(
            {
                "id": key,
                "count": len(valid),
                "paired_direction": direction,
                "margin_change": float(diff[key]),
                "median": float(valid.median()),
            }
        )
    return chosen, values.set_index(["sample", "view", "method"])


@torch.no_grad()
def samples(cfg, base):
    path = base / "primary"
    meta = read(path / "protocol.json")
    seed = meta["seeds"][0]
    chosen, obs = choose_examples(path, seed)
    clf, views, _, ids, info = inputs(cfg, "primary")
    label = info["data"]["classes"]
    lookup = {sid: j for j, sid in enumerate(ids)}
    files = {
        method: np.load(
            existing_image(path, seed, "pgd", method), mmap_mode="r", allow_pickle=False
        )
        for method in ["uniform", "attention"]
    }
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.6), layout="constrained")
    for ax, name in zip(
        axes[0],
        ["干净参考", "PGD 输入", "动态均匀", "动态注意力", "时刻增量", "输出绝对差"],
    ):
        ax.set_title(name)
    for i, entry in enumerate(chosen):
        sid = entry["id"]
        index = lookup[sid]
        x = views["pgd"][index : index + 1].cuda()
        a = obs.loc[(sid, "pgd", "attention")]
        u = obs.loc[(sid, "pgd", "uniform")]
        h = priorities(x, clf)["attention"]
        t = times(float(a.gate), h, 150, 240)
        w = t.cpu().numpy()[0, 0] - a.mean_T
        z = files["attention"][index, 0]
        ref = files["uniform"][index, 0]
        imgs = [
            views["clean"][index, 0],
            views["pgd"][index, 0],
            ref,
            z,
            w,
            np.abs(z - ref),
        ]
        captions = [
            sid.split("/")[-1],
            label[int(a.raw_pred)],
            label[int(u.pred)],
            label[int(a.pred)],
            "蓝 −60  ·  红 +60",
            "黑 0  ·  黄 0.10",
        ]
        for j, (ax, img, cap) in enumerate(zip(axes[i], imgs, captions)):
            ax.imshow(
                img,
                cmap="gray" if j < 4 else "RdBu_r" if j == 4 else "inferno",
                vmin=-60 if j == 4 else 0,
                vmax=1 if j < 4 else 60 if j == 4 else 0.10,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            color = (
                "#34485a"
                if j not in (1, 2, 3)
                else "#137362"
                if cap == label[int(a.label)]
                else "#b34429"
            )
            ax.set_xlabel(cap, color=color, fontsize=11)
        axes[i, 0].set_ylabel(
            ("救回" if i == 0 else "改错") + "   /   " + label[int(a.label)]
        )
    fig.suptitle(
        "同一高斯场和全图平均时刻，改变位置后的两种结果    /    种子 8741", fontsize=15
    )
    fig.savefig(path / "examples.png", dpi=155)
    plt.close(fig)
    record(path / "examples.json", chosen)
    print(chosen)


if __name__ == "__main__":
    style()
    torch.set_num_threads(3)
    cfg = config()
    _, base = setup(cfg)
    if (base / "gate_audit/summary.csv").exists():
        gate_plot(base)
    if (base / "primary/summary/single_paired.csv").exists():
        effects(base / "primary")
    samples(cfg, base)
