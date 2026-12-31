"""Render the paired study from archived tables and a few rounded local examples."""
from __future__ import annotations

import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from .protocol import test_cohort
from .report import SOURCES
from .resources import RECORDS, folder, res

FIGURES = RECORDS.parent/"figures"
NAVY = "#142f46"
BLUE = "#2662a9"
TEAL = "#008373"
RUST = "#c44f2e"
MUTED = "#516778"
LIGHT = "#dce6ec"
NAMES = dict(clean="干净", pgd="PGD", fgsm="FGSM", autoattack="AutoAttack")
LABELS = dict(input="原始输入", ddpm="无引导 DDPM", agdm="AGDM · 1", adapted="恒定 · 320",
              ordinary="普通网络 · 1", adapted_ordinary="普通网络 · 320",
              multi_late="固定后期引导", entropy="熵控制", variance="方差控制", joint="联合控制",
              random="随机重排", matched="均值常数", maxp="最大概率", sar_both="熵 ＋ 结构",
              stress_late="固定后期 · 320", stress_selected="熵控制 · 320",
              diffpure_70="DiffPure · 70", diffpure_120="DiffPure · 120")


def configure():
    available = {f.name for f in font_manager.fontManager.ttflist}
    name = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if s in available), None)
    if name is None:
        raise RuntimeError("A Chinese font is required to render the study")
    plt.rcParams.update({"font.family": [name, "DejaVu Sans"], "font.size": 11, "text.color": NAVY,
                         "axes.labelcolor": NAVY, "axes.titleweight": "bold", "axes.unicode_minus": False,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": LIGHT, "grid.color": LIGHT,
                         "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white"})
    FIGURES.mkdir(parents=True, exist_ok=True)


def table(name):
    with (RECORDS/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def export(fig, key, title, caption):
    fig.text(.035, .95, title, fontsize=18, weight="bold", va="top")
    fig.text(.035, .035, caption, fontsize=10, color=MUTED, va="bottom")
    fig.savefig(FIGURES/(key+".png"), dpi=150)
    plt.close(fig)


def ranking():
    val = res.read_json(RECORDS/"validation.json")["calibration"]["stats"]
    names = ["验证 · 干净", "验证 · PGD10", "验证 · 攻击辅助网络"]
    rows = [val[k] for k in ("clean", "pgd", "aux_pgd")]
    fixed = res.read_json(RECORDS/"reliability.json")
    names += ["测试 · "+NAMES[k] for k in SOURCES]
    rows += [fixed[k]["multi"] for k in SOURCES]
    keys = ["neg_entropy", "neg_variance", "joint", "similarity", "maxp"]
    matrix = np.array([[r["rank_auc"][k] for k in keys] for r in rows], float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.18, right=.96, top=.77, bottom=.19, wspace=.2)
    cmap = LinearSegmentedColormap.from_list("quality", ["#f9d4c4", "#f4f7f8", "#a3dcd5", "#00685e"])
    a.imshow(matrix, aspect="auto", vmin=.3, vmax=1, cmap=cmap)
    a.set_yticks(np.arange(len(names)), names)
    a.set_xticks(range(5), ["负熵", "负方差", "联合", "特征相似", "最大概率"])
    a.tick_params(length=0, pad=8)
    a.set_title("正确参考排在错误参考前的概率（AUROC）", loc="left", pad=12)
    for (i, j), value in np.ndenumerate(matrix):
        a.text(j, i, f"{value:.3f}", color="white" if value>.85 else NAVY,
               va="center", ha="center", size=11, weight="bold" if value == matrix[i].max() else "normal")
    start = np.zeros(len(rows))
    for q, color in enumerate([TEAL, "#79bdb7", "#e7ad85", RUST]):
        v = np.array([r["quartile_errors"][q] for r in rows])
        b.barh(range(len(rows)), v, left=start, height=.6, color=color, label=["最高", "次高", "次低", "最低"][q])
        for i, count in enumerate(v):
            if count > (max(r["wrong"]["n"] for r in rows)*.05):
                b.text(start[i]+count/2, i, str(count), ha="center", va="center",
                       color="white" if q in (0, 3) else NAVY, size=10)
        start += v
    b.set_xlim(0, max(start)*1.18)
    for i, count in enumerate(start):
        b.text(count+max(start)*.018, i, str(int(count)), va="center", size=10)
    b.set_ylim(len(rows)-.5, -.5)
    b.set_title("联合可靠性各四分位里的误判数", loc="left", pad=12)
    b.set_yticks([])
    b.set_xticks([])
    b.spines[["left", "bottom"]].set_visible(False)
    b.legend(ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, -.01), handlelength=1.3,
             borderaxespad=0, columnspacing=1.1)
    for ax in (a, b):
        ax.axhline(2.5, lw=1.5, color=NAVY)
    export(fig, "ranking", "辅助网络多次判断一致，能否说明参考可信？",
           "每张输入观测 4 次。验证集每行 413 张，测试集每行 200 张。右图分组按联合系数从高到低排列，条末数字为全部误判数。")


def fixed_effects():
    data = {(row["source"], row["method"]): row for row in table("fixed.csv")}
    pool = {(r["method"], r["reader"]): r for r in table("pooled.csv") if r["anchor"] == "ddpm"}
    methods = ["input", "diffpure_70", "diffpure_120", "ddpm", "agdm", "adapted", "multi_late", "entropy",
               "variance", "joint", "maxp", "random", "matched", "sar_both"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 7.5), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.17, right=.947, top=.81, bottom=.15, wspace=.26)
    y = np.arange(len(methods))
    for i, key in enumerate(methods):
        if i%2 == 0:
            for ax in (a, b):
                ax.axhspan(i-.5, i+.5, color="#f2f6f9", lw=0)
    for s, c in zip(SOURCES[1:], (BLUE, RUST, TEAL)):
        a.scatter([float(data[s, k]["resnet18"])/2 for k in methods], y, s=42, color=c,
                  label=NAMES[s], edgecolor="white", lw=.7, zorder=3)
    a.set_yticks(y, [LABELS[k] for k in methods])
    a.set_xlim(-2, 102)
    a.set_xlabel("净化图分类准确率（%）")
    a.set_title("原分类器在各固定攻击下的读出", loc="left", pad=33)
    a.legend(ncol=3, fontsize=9, bbox_to_anchor=(0, 1.0), loc="lower left", borderaxespad=0)
    b.axvline(0, lw=1, color=MUTED)
    for name, color, offset, label in (("original", BLUE, -.13, "原分类器"), ("other_mean", TEAL, .13, "三个独立分类器的均值")):
        for i, k in enumerate(methods):
            if k in ("ddpm", "input"):
                continue
            point = pool[k, name]
            center, lo, hi = [float(point[field]) for field in ("delta_pp", "lo95", "hi95")]
            b.plot([lo, hi], [i+offset]*2, color=color, lw=1.6)
            b.scatter(center, i+offset, color=color, s=24, zorder=3, label=label if i == 1 else None)
    b.set_title("相对无引导 DDPM 的配对变化", loc="left", pad=33)
    b.legend(ncol=2, fontsize=9, bbox_to_anchor=(0, 1.0), loc="lower left", borderaxespad=0)
    b.set_xlabel("三种攻击等权平均的准确率变化（百分点）")
    b.tick_params(left=False, labelleft=False)
    for ax in (a, b):
        ax.set_ylim(len(methods)-.5, -.5)
        ax.grid(axis="x", lw=.6)
        ax.spines["left"].set_visible(False)
    export(fig, "fixed", "同一张净化图交给四个冻结分类器",
           "每种攻击使用同一批 200 张图。右图横线为按底图编号、类别分层重采样的 95% 区间。独立分类器只读图，固定攻击均来自原始 ResNet-18。")


def examples(cfg, source, indices):
    """8-bit local copies are for display only. All predictions come from FP32 records."""
    root = folder(cfg)/"fixed_0"/source
    test, groups, _, _ = test_cohort(cfg)
    y = test.labels.numpy()
    classes = test.fingerprint["classes"]
    names = ["input", "ddpm", "agdm", "entropy", "adapted", "adapted_ordinary"]
    images = {n: torch.load(root/(n+".pt"), map_location="cpu", weights_only=True) for n in names[1:]}
    images["input"] = (groups[source]*255).round().byte()
    predictions = {n: res.read_json(root/(n+".json"))["rows"]["resnet18"] for n in names}
    refs = res.read_json(root/"reference.json")["rows"]["multi"]
    fig, axes = plt.subplots(len(indices), 8, figsize=(14.5, 2.08*len(indices)+1.65), squeeze=False)
    fig.subplots_adjust(left=.038, right=.982, top=.83, bottom=.13, wspace=.09, hspace=.39)
    keys = ["truth", *names, "delta"]
    titles = ["干净参照", NAMES[source]+" 输入", "无引导 DDPM", "AGDM · 1", "熵控制", "鲁棒网络 · 320",
              "普通网络 · 320", "两种 320 的差值"]
    for i, idx in enumerate(indices):
        for j, k in enumerate(keys):
            ax = axes[i, j]
            if k == "delta":
                diff = images["adapted"][idx, 0].float()-images["adapted_ordinary"][idx, 0].float()
                ax.imshow(diff.abs(), cmap="magma", vmin=0, vmax=6, interpolation="nearest")
                caption, color = "辅助参考 "+classes[refs[idx]], TEAL if refs[idx] == y[idx] else RUST
            else:
                z = test.clean[idx, 0]*255 if k == "truth" else images[k][idx, 0].float()
                ax.imshow(torch.log1p(z), vmin=0, vmax=np.log(256.), cmap="gray", interpolation="nearest")
                label = y[idx] if k == "truth" else predictions[k][idx]
                caption = f"#{idx:03d}  {classes[label]}" if k == "truth" else classes[label]
                color = NAVY if k == "truth" else TEAL if label == y[idx] else RUST
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(caption, color=color, labelpad=3, fontsize=9.5, weight="bold")
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=10, pad=7)
    export(fig, "examples_"+source, f"{NAMES[source]}样例　相同扩散噪声下的图像与读出",
           "灰度图统一采用 log(1 + 255x) 显示。第 2–7 列为原分类器输出，绿色为判对，橙色为判错。末列为绝对差值（0–6 灰度级），下方标注四次观测的参考类别。")


def choose_examples(cfg, source):
    """First occurrence of each diagnostic pattern, then fill with unused classes."""
    root = folder(cfg)/"fixed_0"/source
    y = np.arange(200)%10
    def correct(key):
        return np.array(res.read_json(root/(key+".json"))["rows"]["resnet18"]) == y
    ref = np.array(res.read_json(root/"reference.json")["rows"]["multi"]) == y
    base, guided, scaled, ordinary = map(correct, ("ddpm", "entropy", "adapted", "adapted_ordinary"))
    selected = []
    for mask in (ref & base & ~ordinary, ~ref & guided, ref & ~guided, ~base & scaled, base & ~scaled,
                 ref & guided & ordinary):
        for idx in np.flatnonzero(mask):
            if int(idx) not in selected:
                selected.append(int(idx))
                break
        if len(selected) == 4:
            break
    for idx in range(10):
        if len(selected) < 4 and idx not in y[selected]:
            selected.append(idx)
    return selected


def ordinary_paths():
    paths = table("ordinary_trajectory.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.55))
    fig.subplots_adjust(left=.08, right=.96, top=.73, bottom=.21, wspace=.23)
    for mode, name, color, marker in (("ddpm", "无引导", MUTED, "o"), ("both", "两项", RUST, "s"),
                                      ("class_only", "仅当前类别", "#d69721", "x"),
                                      ("feature_only", "仅特征", TEAL, "v"),
                                      ("soft_input", "输入软类别＋特征", BLUE, "D")):
        for ax, source in zip(axes, ("clean", "pgd")):
            subset = [p for p in paths if p["method"] == mode and p["source"] == source]
            ax.plot([int(p["t"]) for p in subset], [int(p["hits"])/2 for p in subset],
                    marker=marker, color=color, label=name, linewidth=2, markersize=4)
    for ax, title in zip(axes, ("干净输入", "固定 PGD 输入")):
        ax.set_xlim(72, -2)
        ax.set_ylim(-2, 104)
        ax.grid(axis="y", lw=.6)
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlabel("剩余反向步数")
        ax.set_ylabel("当前图分类准确率（%）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), bbox_to_anchor=(.05, .865), loc="upper left", fontsize=10)
    export(fig, "ordinary_paths", "压力诊断　普通分类器在反向过程中如何改变判断",
           "每组 200 张，普通 ResNet-18 同时作为引导网络和读图网络。引导强度 320 来自鲁棒辅助网络的验证选择。0 对应最后输出。")


def trajectory():
    rows = [r for r in table("trajectory.csv") if r["ref"] == "all" and r["source"] == "pgd"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.6))
    fig.subplots_adjust(left=.085, right=.96, top=.78, bottom=.22, wspace=.27)
    t = [int(p["t"]) for p in rows]
    for key, label, color in (("current_correct", "辅助网络读当前状态", RUST),
                              ("x0_aux_correct", "辅助网络读该步干净估计", TEAL),
                              ("x0_orig_correct", "原分类器读该步干净估计", BLUE)):
        a.plot(t, [float(p[key])*100 for p in rows], lw=2, label=label, color=color)
    for key, label, color in (("class_norm", "当前类别项", BLUE), ("feature_norm", "参考特征项", TEAL),
                              ("sar_norm", "SAR 联合项（已乘 0.1）", RUST)):
        b.semilogy(t, [float(p[key]) for p in rows], lw=2, label=label, color=color)
    for ax in (a, b):
        ax.set_xlim(70, 1)
        ax.grid(axis="y", lw=.6)
        ax.set_xlabel("剩余反向步数")
        ax.legend(loc="best", fontsize=9)
    a.set_ylim(0, 102)
    a.set_title("不同网络与不同输入的判对率", loc="left", pad=10)
    a.set_ylabel("准确率（%）")
    b.set_title("相同轨迹下各引导方向能推动多远", loc="left", pad=10)
    b.set_ylabel("单位强度时方差乘梯度的平均 L2 范数")
    export(fig, "trajectory", "固定 PGD　沿无引导轨迹拆分 70 步条件信息",
           "同一批 200 张图。右图用对数纵轴，计入逐像素方差，尚未乘样本门控或时间日程。每条曲线均在同一条无引导路径上测量。")


def adaptive():
    rows = table("adaptive/primary/summary.csv")
    names = [LABELS[r["method"]] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.6))
    fig.subplots_adjust(left=.18, right=.965, top=.76, bottom=.2, wspace=.16)
    other = ["mobilenet_v1", "vgg19", "vit_tiny_patch16"]
    y = np.arange(len(rows))
    for ax in (a, b):
        ax.set_yticks(y)
        ax.set_xlim(-1, 102)
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_xlabel("分类准确率（%）")
        ax.grid(axis="x", lw=.6)
    a.set_yticks(y, names)
    b.set_yticklabels([])
    a.set_title("直接攻击的防御链", loc="left", pad=30)
    b.set_title("同一净化图与输入的其他读出", loc="left", pad=30)
    for ax, values, label, color, offset in (
            (a, [float(r["resnet18"])*100 for r in rows], "单次净化的平均值", BLUE, -.12),
            (a, [float(r["mean_logits"])/2 for r in rows], "4 次平均 logits", TEAL, .12),
            (b, [np.mean([float(r[k]) for k in other])*100 for r in rows], "其他三分类器均值", BLUE, -.12),
            (b, [float(r["auxiliary_input"])/2 for r in rows], "辅助网络直接读输入", RUST, .12)):
        ax.scatter(values, y+offset, c=color, s=38, label=label)
    for ax in (a, b):
        ax.legend(ncol=2, fontsize=9, bbox_to_anchor=(0, 1.0), loc="lower left", borderaxespad=0)
    export(fig, "adaptive", "每条防御链独立优化 PGD10 × EOT4",
           "每个方法 200 张，攻击完成后再用 4 条独立随机路径读图。右图为对左侧原分类器防御链攻击的迁移结果。各方法输入扰动不同。")


def noisy_state():
    data = table("noisy_state.csv")
    levels = [0, 1, 5, 10, 20, 35, 50, 70]
    def values(model, kind, key):
        return [np.mean([float(r[key]) for r in data if int(r["level"]) == t
                         and r["model"] == model and r["condition"] == (kind if t else "clean")])
                *(100 if key == "confidence" else 100/413) for t in levels]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.5))
    fig.subplots_adjust(left=.085, right=.97, top=.76, bottom=.22, wspace=.21)
    for net, mode, color, label in (
        ("ordinary", "conditional_mean", BLUE, "普通网络 · 裁剪后的条件均值"),
        ("ordinary", "noisy", RUST, "普通网络 · 实际噪声"),
        ("trades", "noisy", TEAL, "TRADES · 实际噪声"),
    ):
        a.plot(levels, values(net, mode, "hits"), label=label, lw=2.3, color=color, marker="o", ms=4)
    for key, label, color in (("confidence", "最高类别概率的均值", NAVY), ("zil131", "预测为 ZIL131 的比例", RUST),
                              ("wrong_confident", "判错且置信度高于 90% 的比例", "#c38b29")):
        b.plot(levels, values("ordinary", "noisy", key), label=label, lw=2.3, color=color, marker="o", ms=4)
    a.set_title("同一批干净图，改变送给分类器的状态", loc="left", pad=12)
    b.set_title("普通网络读实际加噪图", loc="left", pad=12)
    for ax in (a, b):
        ax.set_ylim(-2, 104)
        ax.set_xlim(-2, 72)
        ax.set_xticks([0, 10, 20, 35, 50, 70])
        ax.set_xlabel("前向加噪档位")
        ax.grid(axis="y", lw=.6)
        ax.legend(loc="center right" if ax is a else "lower right", fontsize=8.8)
    a.set_ylabel("准确率（%）")
    b.set_ylabel("占比（%）")
    export(fig, "noisy_state", "高置信度的错误可以在第一次反向更新前就出现",
           "验证集 413 张，未加攻击。每个非零档位使用 4 个噪声场取均值。裁剪后的条件均值保留亮度偏移，去除特定噪声实现。")
