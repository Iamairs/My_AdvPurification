"""Render paired comparisons from archived tables. Examples also require local image caches."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/research/mimicdiffusion"
OUT = DOC / "figures"
DATASETS = {"mstar": "MSTAR Linear", "cifar10": "CIFAR-10"}
NAVY, MUTED, TEAL, CORAL = "#122c43", "#52667b", "#007969", "#bd4c29"
PGD = "pgd_8_255"


def style():
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei"):
        try:
            font_manager.findfont(font, fallback_to_default=False)
        except ValueError:
            continue
        mpl.rcParams.update({"font.family": font, "font.size": 11, "text.color": NAVY,
                             "axes.unicode_minus": False, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.spines.left": False,
                             "axes.edgecolor": "#ccd8e0", "axes.labelcolor": MUTED,
                             "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": NAVY})
        return
    raise RuntimeError("Please install a Chinese font such as Noto Sans CJK SC")


def table(ds, key):
    with (DOC/ds/(key+".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def record(ds, key):
    return json.loads((DOC/ds/(key+".json")).read_text(encoding="utf-8"))


def title(fig, heading, subtitle):
    fig.text(.035, .958, heading, va="top", fontsize=19, weight="bold")
    fig.text(.035, .898, subtitle, va="top", fontsize=11, color=MUTED)


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+".png"), dpi=145, facecolor="white", metadata={"Software": "matplotlib"})
    plt.close(fig)


def axis_style(ax):
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4ebf0", linewidth=.75)


def pick_cases(labels, preds):
    """First eligible ID in each joint outcome. Neither error magnitude nor image appearance is used."""
    clean, attack, dp, mimic = (a == labels for a in preds)
    pairs = [(True, True, "两者都对"), (True, False, "仅 DiffPure 对"),
             (False, True, "仅公开版对"), (False, False, "两者都错")]
    for a, b, label in pairs:
        ids = np.flatnonzero(clean & ~attack & (dp == a) & (mimic == b))
        if len(ids):
            yield label, int(ids[0]), len(ids)


def cached(ds, methods, name, route):
    import torch
    path = ROOT / "outputs/mimicdiffusion" / ds / name / (route+".pt")
    with path.open("rb") as fp:
        if hashlib.sha256(fp.read()).hexdigest() != methods[name]["files"][route]:
            raise ValueError(f"Image cache differs from the report: {path}")
    batch = torch.load(path, map_location="cpu", weights_only=True)
    return {k: batch[k].numpy() for k in ("image", "pred", "rmse")}


def examples(ds):
    cohort, methods = record(ds, "cohort"), record(ds, "methods")
    labels, names = np.array(cohort["labels"]), cohort["classes"]
    columns = [("input", "clean", "干净原图"), ("input", PGD, "PGD-20 输入"),
               ("diffpure", PGD, "DiffPure"), ("public", PGD, "Mimic 公开版"),
               ("public", "clean", "公开版净化干净图")]
    if "calibrated" in methods:
        rho = methods["calibrated"]["spec"]["rho"]
        columns.insert(4, ("calibrated", PGD, f"验证选取 ρ={rho:g}"))
    batches = [cached(ds, methods, m, r) for m, r, _ in columns]
    cases = list(pick_cases(labels, [v["pred"] for v in batches[:4]]))
    if not cases:
        raise ValueError("No eligible PGD cases")
    h, w = len(cases), len(columns)
    fig, axes = plt.subplots(h, w, figsize=(2.08*w+2, 2.36*h+1.95), squeeze=False)
    fig.subplots_adjust(left=.148, right=.982, top=.806, bottom=.071, hspace=.32, wspace=.10)
    title(fig, DATASETS[ds]+"   /   同一原片的净化结果",
          "按两种方法对 PGD-20 的判断分组，每组取首个编号。图下注明预测类别与相对原图的 RMSE（0–255）。")
    for i, (label, j, count) in enumerate(cases):
        print(ds, label, count, cohort["ids"][j])
        for k, (ax, batch, col) in enumerate(zip(axes[i], batches, columns, strict=True)):
            a = batch["image"][j]
            ax.imshow(a[0] if a.shape[0] == 1 else a.transpose(1,2,0),
                      vmin=0, vmax=1, cmap="gray", interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if not i:
                ax.set_title(col[2], fontsize=11, pad=10, weight="bold")
            if not k:
                ax.text(-.12, .66, label, fontsize=11, ha="right", va="center", weight="bold",
                        transform=ax.transAxes)
                ax.text(-.12, .41, f"组内 {count} 张\n真类 {names[labels[j]]}", ha="right",
                        va="center", fontsize=10, linespacing=1.65, color=MUTED, transform=ax.transAxes)
            p, error = batch["pred"][j], batch["rmse"][j]
            ax.set_xlabel(f"{names[p]}   {error:.1f}", color=TEAL if p == labels[j] else CORAL,
                          fontsize=10, labelpad=6)
    fig.text(.037, .015, "绿色为判对，橙色为判错。末列单独处理无攻击的原图，使用相同的初始噪声。", color=MUTED, fontsize=10)
    finish(fig, ds+"_examples")


def trajectories():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5))
    fig.subplots_adjust(left=.069, right=.974, bottom=.19, top=.705, wspace=.2)
    title(fig, "公开版在什么阶段受参考图影响", "固定当前干净估计，比较它与受扰图、原图的残差符号。浅色区域是实际施加引导的区间。")
    for ax, (field, name, unit) in zip(axes, (("sign_difference", "符号不一致的像素分量", "%"),
                                                   ("estimate_rmse", "当前干净估计相对原图的 RMSE", "")), strict=True):
        axis_style(ax)
        ax.axvspan(21, 89, color="#e8f2f6", zorder=-2)
        for ds, color in zip(DATASETS, (TEAL, CORAL), strict=True):
            rows = [r for r in table(ds, "trajectories") if r["method"] == "public" and r["scope"] == "attacked"]
            x = [int(r["index"]) for r in rows]
            y = [float(r[field])*(100 if unit else 1) for r in rows]
            ax.plot(x, y, "o-", color=color, ms=4.1, lw=2, label=DATASETS[ds])
        ax.set_title(name, loc="left", weight="bold", pad=10, fontsize=12)
        ax.set(ylim=(0, None), xlim=(-1, 100), xticks=[0,21,40,60,80,89,99])
        ax.set_xlabel("反向更新编号（从 0 开始）", labelpad=9)
        if unit:
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.988,.98), frameon=False, ncol=2)
    fig.text(.034, .025, "每点为 200 张原片 × 3 种固定攻击的均值。仅在标记处采样，连线帮助阅读。RMSE 按 0–255 计算。", color=MUTED, fontsize=10)
    finish(fig, "trajectories")


def matched_errors():
    """Use one common clean-correct subset for all three methods, then split their errors."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8))
    fig.subplots_adjust(left=.115, right=.964, bottom=.23, top=.72, wspace=.44)
    title(fig, "干净原片都判对时，受扰后还会错多少",
          "只保留原片与三种净化结果都判对的干净图，再取攻击成功的判断。条形长度为错误率，右侧为错误数 / 总数。")
    for ax, ds in zip(axes, DATASETS, strict=True):
        samples = table(ds, "samples")
        y = np.asarray(record(ds, "cohort")["labels"])
        keys = ("diffpure", "public", "calibrated")
        pred = {k: np.asarray([int(r["pred"]) for r in samples if r["method"] == k]).reshape(4, len(y))
                for k in ("input", *keys)}
        ids = np.logical_and.reduce([v[0] == y for v in pred.values()])
        success = ids & (pred["input"][1:] != y)
        n = success.sum()
        same = np.asarray([((pred[k][1:] == pred["input"][1:]) & success).sum() for k in keys])
        wrong = np.asarray([((pred[k][1:] != y) & success).sum() for k in keys])
        print(ds, "all three matched", int(ids.sum()), n, "same", same, "wrong", wrong)
        ax.barh([2,1,0], 100*same/n, height=.48, color=CORAL, label="仍为攻击输入的错误类别")
        ax.barh([2,1,0], 100*(wrong-same)/n, left=100*same/n, height=.48, color="#7698ad", label="其他错误类别")
        for i, v in enumerate(wrong):
            ax.text(100*v/n+2, 2-i, f"{v}/{n}", ha="left", va="center", fontsize=10.5)
        ax.set_yticks([2,1,0], ["DiffPure","公开版", "验证选值"])
        ax.set(xlim=(0,102), xticks=[0,25,50,75,100], ylim=(-.6,2.6))
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4ebf0", linewidth=.75)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(100, decimals=0))
        ax.set_title(f"{DATASETS[ds]}    /    {ids.sum()} 张原片", loc="left", weight="bold", pad=10, fontsize=12)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5,.034), frameon=False, ncol=2)
    finish(fig, "matched")


def development():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6))
    fig.subplots_adjust(left=.063, right=.97, bottom=.21, top=.70, wspace=.19)
    title(fig, "公开版引导强度对干净验证图的影响", "各数据集单独取 100 张验证图。大圆圈为按判对数选定的系数，虚线为公开默认值。")
    for ax, field, caption in zip(axes, ("correct", "rmse"), ("正确率", "相对原图的 RMSE"), strict=True):
        axis_style(ax)
        ax.axvline(3, color=MUTED, ls="--", lw=1, zorder=1)
        for ds, color in zip(DATASETS, (TEAL, CORAL), strict=True):
            values = record(ds, "selection")
            x = np.arange(len(values["rows"]))
            y = [r[field] for r in values["rows"]]
            best = values["identity"]["ratios"].index(values["selected"])
            ax.plot(x, y, "o-", color=color, lw=2, ms=5, label=DATASETS[ds])
            ax.scatter([best],[y[best]], s=125, facecolors="white", edgecolors=color, lw=2, zorder=3)
            ax.scatter([best],[y[best]], s=16, color=color, zorder=4)
            ax.set_xticks(x, [f"{v['rho']:g}" for v in values["rows"]], fontsize=9.5)
        if field == "correct":
            ax.set_ylim(0,105)
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100, decimals=0))
        else:
            ax.set_ylim(0,None)
        ax.set_title(caption, loc="left", fontsize=12, weight="bold", pad=9)
        ax.set_xlabel("引导系数 ρ（按倍数排列）", labelpad=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.985,.98), frameon=False, ncol=2)
    fig.text(.035, .032, "只更改 ρ，保持 16 张的参考分母和 69 次引导。测试图和攻击缓存不参与选值。", color=MUTED, fontsize=10)
    finish(fig, "calibration")


def performance():
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.25))
    fig.subplots_adjust(left=.087, right=.98, top=.792, bottom=.109, hspace=.55)
    title(fig, "干净图与固定攻击下的分类准确率", "每个数据集使用一个 ResNet-18。各条件 200 张，同一原片的三种攻击等权平均。")
    pairs = [("input", "未处理", "#7c8da0"), ("diffpure", "DiffPure", TEAL), ("public", "Mimic 公开版", CORAL)]
    for ax, ds in zip(axes, DATASETS, strict=True):
        values = {(r["method"],r["scope"]):float(r["accuracy"]) for r in table(ds, "summary")}
        scopes = ("clean", PGD, "fgsm_8_255", "autoattack_8_255", "attacked")
        axis_style(ax)
        ax.axvspan(3.5, 4.5, color="#eef4f7", zorder=-2)
        for j, (key, method, color) in enumerate(pairs):
            h = [values[key, field] for field in scopes]
            bars = ax.bar(np.arange(5)+(j-1)*.25, h, .225, color=color, label=method)
            ax.bar_label(bars, labels=[f"{v:.1f}" if i < 4 else f"{v:.2f}" for i,v in enumerate(h)],
                         padding=3, fontsize=9.5, color=color)
        ax.set(ylim=(0,114), xlim=(-.5,4.5), yticks=[0,25,50,75,100], xticks=np.arange(5),
               xticklabels=["干净图","PGD-20","FGSM","AutoAttack","三攻击平均"])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
        ax.set_title(DATASETS[ds], loc="left", fontsize=13, weight="bold", pad=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.985,.865), frameon=False, ncol=3)
    fig.text(.036, .022, "攻击样本来自已有缓存，预算为 8/255。此图不衡量针对完整净化链的自适应攻击。", color=MUTED, fontsize=10)
    finish(fig, "performance")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples", action="store_true", help="Also read locally computed images for example panels")
    args = p.parse_args()
    style()
    trajectories()
    performance()
    if all((DOC/ds/"selection.json").exists() for ds in DATASETS):
        development()
        if all("calibrated" in record(ds, "methods") for ds in DATASETS):
            matched_errors()
    if args.examples:
        for dataset in DATASETS:
            examples(dataset)
