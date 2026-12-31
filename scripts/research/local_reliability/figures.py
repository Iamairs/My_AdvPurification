"""从已归档结果和校验过的末图绘制成败实例、掩码分布与误差分解。"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.research.local_reliability import protocol as p
from scripts.research.local_reliability import coupling_report as analysis, report as rep

FOLDER = p.DOC/"figures"
INK, GRAY = "#142C45", "#45617B"
BLUE, TEAL, AMBER, RED = "#1A568D", "#006E61", "#B75711", "#AE362B"


def setup():
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN", "SimHei", "DengXian")
    font = next((family for family in choices if family in {f.name for f in font_manager.fontManager.ttflist}), None)
    if not font:
        raise RuntimeError("需要支持中文的图形字体")
    plt.rcParams.update({"axes.unicode_minus": False, "axes.labelcolor": INK, "font.family": [font, "DejaVu Sans"],
                         "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 10})
    FOLDER.mkdir(parents=True, exist_ok=True)


def rgb(x):
    return x.expand(3, -1, -1).permute(1, 2, 0).numpy()


def grid(title, subtitle, headers, rows, basename):
    nr, nc = len(rows), len(headers)
    width, height = nc*1.76, nr*2.14+1.08
    fig, axes = plt.subplots(nr, nc, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=.023, right=.981, top=1-1.18/height, bottom=.42/height, wspace=.064, hspace=.31)
    fig.text(.023, 1-.13/height, title, va="top", weight="bold", fontsize=15)
    fig.text(.023, 1-.55/height, subtitle, va="top", fontsize=9.4, color=GRAY)
    for i, row in enumerate(rows):
        for j, (img, caption, good) in enumerate(row):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(headers[j], fontsize=10.2, pad=7)
            ax.imshow(img, interpolation="nearest")
            ax.set_axis_off()
            color = GRAY if good is None else (TEAL if good else RED)
            ax.text(.5, -.05, caption, fontsize=9.1, transform=ax.transAxes, ha="center", va="top", color=color)
    fig.savefig(FOLDER/(basename+".png"), dpi=150, facecolor="white")
    plt.close(fig)


def choose(first, second, eligible):
    indices, counts = [], []
    for a, b in [(True, False), (False, True), (True, True), (False, False)]:
        here = torch.where((first == a) & (second == b) & eligible)[0]
        counts.append(dict(a=a, b=b, count=int(len(here))))
        if len(here):
            indices.append(int(here[0]))
    return indices, counts


def examples(tab, *, masks):
    key = tab.groups[1 if masks else 3]
    names = [path.split("/")[1] for path in tab.meta["ids"][:10]]
    clean = tab.load("raw", "clean")["output"]
    if masks:
        methods = ["raw", "top15", "response15", "shift_response15", "u200"]
        comp = ["response15", "top15"]
        caption = "PGD-20    |    固定 15% 强噪面积，替换 D&C 的选区依据"
        headers = ["原片", "受扰输入", "注意力选区", "注意力末图", "扩散响应选区", "扩散响应末图", "平移选区末图", "统一 200 档"]
        sub = "橙色标出强噪区域。按扩散响应及注意力末图的对错组合各取首例。图下为预测类别和相对原片的 RMSE。"
        stem = "masks"
    else:
        methods = ["raw", "dc200", "direct120", "direct20", "double_probe", "single", "positive"]
        comp = ["positive", "direct120"]
        caption = "AutoAttack    |    从受扰输入到不同净化结果"
        headers = ["原片", "受扰输入", "D&C 原档", "旧配对 120 档", "普通 20 步", "两倍弱修正", "均值残差引导", "正向残差引导"]
        sub = "仅取有扰动的输入，按正向引导与旧配对 120 档的对错组合各取首例。下方为预测类别和 RMSE。绿色判对，红色判错。"
        stem = "cases"
    rec = {k: analysis.fetch(tab, k, key) for k in methods}
    good = {k: v["scores"]["resnet18"].eq(tab.labels) for k, v in rec.items()}
    changed = (rec["raw"]["output"] != clean).flatten(1).any(1)
    chosen, counts = choose(good[comp[0]], good[comp[1]], changed)
    rows = []
    for j in chosen:
        row = [(rgb(clean[j]), names[int(tab.labels[j])]+"  ·  #"+str(j), None)]
        for k in methods:
            item = rec[k]
            if masks and k in comp:
                region = item["mask"][j].permute(1, 2, 0).numpy().astype(bool)
                base = rgb(rec["raw"]["output"][j])
                overlay = np.where(region, .3*base+.7*np.asarray([1., .385, .01]), base)
                row.append((overlay.clip(0, 1), f"{region.mean():.2%}", None))
            pred = names[int(item["scores"]["resnet18"][j])]
            rmse = float(item["scores"]["rmse"][j])
            row.append((rgb(item["output"][j]), f"{pred}   {rmse:.1f}", bool(good[k][j])))
        rows.append(row)
    grid(caption, sub, headers, rows, stem)
    atomic_json(FOLDER/(stem+".json"), dict(group=key, seed=tab.seed, first=comp[0], second=comp[1],
                overlap="first per nonempty stratum, nonzero perturbation", counts=counts,
                ids=[tab.meta["ids"][j] for j in chosen], index=chosen, methods=methods,
                protocol=json_hash(tab.meta)))


def values(directory, filename):
    path = p.DOC/"results"/directory/(filename+".csv")
    with path.open(encoding="utf-8", newline="") as stream:
        return {r["variant"]: r for r in csv.DictReader(stream) if r["group"] == "attack_mean"}


def style(ax):
    for k in ("top", "left", "right", "bottom"):
        ax.spines[k].set_visible(False)
    ax.grid(axis="x", lw=.8, color="#D9E2EC")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def summary():
    scores = values("coupling_test", "summary")
    parts = values("coupling_test", "decomposition")
    order = [("raw", "受扰输入"), ("dc200", "D&C 原档"), ("response15", "D&C 响应选区"),
             ("u200", "统一 200 档"), ("direct120", "旧配对 120 档"), ("direct20", "普通 20 步"),
             ("double_probe", "两倍弱修正"), ("single", "均值残差引导"), ("positive", "正向残差引导"),
             ("symmetric", "正负轨迹平均")]
    yy = np.arange(len(order))[::-1]
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.25, 1., 1.3]})
    fig.subplots_adjust(left=.138, right=.974, top=.79, bottom=.18, wspace=.15)
    fig.text(.024, .925, "MSTAR    |    判对目标和恢复原片是两个问题", fontsize=17, weight="bold")
    fig.text(.024, .862, "线性幅度图   /   200 张原片   /   ResNet-18 固定攻击   /   PGD-20、FGSM、AutoAttack 等权   /   单个随机场",
             color=GRAY, fontsize=10.4)
    for i, axis in enumerate((a, b, d)):
        style(axis)
        axis.set_yticks(yy, [v[1] for v in order] if not i else [])
        axis.set_ylim(-.64, len(order)-.35)
        axis.set_title(("分类准确率", "相对原片的 SSIM", "相对原片的均方误差")[i], pad=13,
                       fontsize=11.5, weight="bold", color=INK, loc="left")
        axis.axhline(4.5, lw=.8, color="#B9CAD6")
    for y, (name, _) in zip(yy, order):
        row, m = scores[name], parts[name]
        r, other, ss = (float(row[k]) for k in ("accuracy", "others", "ssim"))
        ax, perp = (float(m[k]) for k in ("axis_valid", "off_axis_valid"))
        a.barh(y, r, height=.43, color=BLUE)
        a.scatter([other], [y], marker="D", zorder=4, s=34, color="#E38128", edgecolors="white", linewidths=.8)
        a.text(1.195, y, f"{100*r:.1f}%", ha="right", va="center", fontsize=9.2)
        b.barh(y, ss, height=.43, color=TEAL)
        b.text(1.14, y, f"{ss:.3f}", ha="right", va="center", fontsize=9.2)
        d.barh(y, ax, height=.43, color=AMBER)
        d.barh(y, perp, height=.43, color="#95B5CC", left=ax)
        d.text(ax+perp+8, y, f"{ax+perp:.1f}", va="center", fontsize=9.2)
    a.set_xlim(0, 1.21)
    a.set_xticks([0, .25, .5, .75, 1.])
    a.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    b.set_xlim(0, 1.16)
    b.set_xticks([0, .25, .50, .75, 1.])
    d.set_xlim(0, 590)
    d.set_xticks(np.arange(0, 501, 100))
    fig.text(.024, .064, "蓝条为原分类器，橙色菱形为其他三个分类器均值。前两列含全部 600 次。右列在有扰动的 597 次上分解，棕色为平行于原扰动的误差，浅蓝为垂直部分。",
             color=GRAY, fontsize=9.2)
    fig.savefig(FOLDER/"overview.png", dpi=155, facecolor="white")
    plt.close(fig)


def mechanism():
    scores = values("coupling_test", "summary")
    scores.update(values("additional_test", "summary"))
    panels = [
        ("在什么位置加噪", [("local_only", "仅局部加噪"), ("local", "方向修正与局部加噪"),
           ("shifted", "仅平移噪声权重"), ("rms", "逐图等强度"),
           ("direction_shift", "仅平移修正方向")]),
        ("修正量由什么组成", [("single", "稳定残差"), ("odd", "符号相关分量"), ("matched_random", "完全换成等幅高斯场"),
           ("matched_z", "稳定残差加等幅高斯场"), ("positive", "原始正向残差")]),
        ("配对训练在哪一步起作用", [("shared_positive", "干净预测 / 干净路径"), ("paired_to_clean", "配对预测 / 干净路径"),
           ("clean_to_paired", "干净预测 / 配对路径"), ("direct20", "无引导 / 配对路径"),
           ("positive", "配对预测 / 配对路径")])]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.62))
    fig.subplots_adjust(left=.024, right=.98, top=.735, bottom=.21, wspace=.1)
    fig.text(.024, .909, "三个干预实验    |    固定图像、入口随机场和 20 步时间表", fontsize=16, weight="bold")
    fig.text(.024, .822, "每项均以同一批受扰输入计算准确率。第二、三栏采用标准入口，第三栏交叉交换生成引导残差和执行反向轨迹的权重。",
             fontsize=10.3, color=GRAY)
    for i, (title, rows) in enumerate(panels):
        axis = axes[i]
        style(axis)
        axis.set_yticks([])
        axis.set_xticks([0, .5, 1.])
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        axis.set_xlim(-.95, 1.42)
        axis.set_ylim(-.55, len(rows)-.45)
        axis.set_title(title, loc="left", pad=10, weight="bold", fontsize=11.3)
        for y, (key, label) in zip(range(len(rows)-1, -1, -1), rows):
            acc = float(scores[key]["accuracy"])
            color = TEAL if key in ("local", "positive") else BLUE
            axis.barh(y, acc, color=color, height=.41)
            axis.text(-.03, y, label, ha="right", va="center", fontsize=9, color=GRAY)
            axis.text(1.37, y, f"{100*acc:.2f}%", ha="right", va="center", fontsize=9.2, color=color)
    fig.text(.024, .052, "配对模型为 direct75_20，干净模型为 shared。完全替换和只替换符号相关分量分别按各自的逐图均方根等幅。跨权重仅用于归因。", color=GRAY, fontsize=9.7)
    fig.savefig(FOLDER/"mechanism.png", dpi=155, facecolor="white")
    plt.close(fig)


def field_compare():
    """额度按原片逐一匹配，横轴为全样本的百分比。"""
    labels = [("D&C 固定 15% 强噪面积", "brightness_test",
               [("top15", "注意力"), ("response15", "扩散响应"), ("dim15", "暗区")]),
              ("弱修正图加等量轨迹变化", "fidelity_test",
               [("bright", "亮区"), ("dark_shift", "平移暗区"), ("dense", "全图"), ("dark", "暗区")]),
              ("等幅高斯噪声与亮度对照", "fidelity_test",
               [("bright_noise", "亮区"), ("shifted_noise", "平移暗区"), ("weak_noise", "全图"),
                ("dark_noise", "暗区"), ("dim_constant", "暗区加常数")])]
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.45))
    fig.subplots_adjust(left=.02, right=.976, top=.7, bottom=.209, wspace=.08)
    fig.text(.02, .897, "强噪面积或改动量相同时，位置还重要吗", fontsize=17, weight="bold")
    fig.text(.02, .795, "蓝条为 ResNet-18 准确率，橙色菱形为其他三个分类器的平均值。每项统计三种固定攻击下的 600 次预测。", color=GRAY, fontsize=10.4)
    for ax, (title, folder, methods) in zip(axes, labels):
        data = values(folder, "summary")
        style(ax)
        ax.set_title(title, loc="left", pad=10, fontsize=11.5, weight="bold")
        ax.set_xlim(-.45, 1.31)
        ax.set_ylim(-.48, 4.52)
        ax.set_xticks([0., .5, 1.])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_yticks([])
        for j, (name, label) in enumerate(methods):
            val = float(data[name]["accuracy"])
            other = float(data[name]["others"])
            y = 4-j
            ax.barh(y, val, color=BLUE, height=.43)
            ax.scatter(other, y, s=45, marker="D", color="#E38128", zorder=4, ec="white", lw=.8)
            ax.text(-.045, y, label, va="center", ha="right", color=GRAY, fontsize=9.5)
            ax.text(1.255, y, f"{100*val:.1f}%", va="center", ha="right", fontsize=9.5)
    fig.text(.02, .045, "左栏只固定面积和采样器。中、右两栏分别按每图裁剪前的改动 RMS 配平。暗、亮区均取 5×5 局部幅度均值排序的 15%。",
             fontsize=9.6, color=GRAY)
    fig.savefig(FOLDER/"positions.png", dpi=160, facecolor="white")
    plt.close(fig)


def field_cases(tab):
    from scripts.research.local_reliability import brightness, fidelity
    names = [path.split("/")[1] for path in tab.meta["ids"][:10]]
    key = tab.groups[1]
    original = tab.load("raw", "clean")["output"]
    raw = tab.load("raw", key)
    weak = tab.load("double_probe", key)
    final = tab.load("positive", key)
    records = {keyname: fidelity.read(tab, keyname, key) for keyname in
               ("dark", "dark_noise", "bright_noise")}
    def correct(rec):
        return rec["scores"]["resnet18"].eq(tab.labels)
    chosen, counts = choose(correct(records["dark_noise"]), correct(records["bright_noise"]),
                            (raw["output"] != original).flatten(1).any(1))
    rows = []
    # 直接取 GPU 生成的掩码，避免局部均值恰好并列时 CPU 和 GPU 的 topk 排序差异。
    mask = p.ev.cross.cached(*brightness.target(tab, key))["mask"]
    for j in chosen:
        def view(rec):
            pred = names[int(rec["scores"]["resnet18"][j])]
            text = f"{pred}   {float(rec['scores']['rmse'][j]):.1f}"
            return rgb(rec["output"][j]), text, bool(correct(rec)[j])
        base = rgb(raw["output"][j])
        use = mask[j].permute(1, 2, 0).numpy().astype(bool)
        painted = np.where(use, .43*base+.57*np.asarray([1., .435, .04]), base).clip(0, 1)
        rows.append([(rgb(original[j]), names[int(tab.labels[j])]+f"  ·  #{j}", None), view(raw),
                     (painted, "局部最暗 15%", None), view(weak), view(records["bright_noise"]),
                     view(records["dark_noise"]), view(records["dark"]), view(final)])
    grid("PGD-20    |    同一弱修正图上改变随机变化的位置",
         "按暗区、亮区加噪的分类对错组合各取首例。图下给出类别及 RMSE。最后一列另用完整 20 步正向引导，作为分类恢复对照。",
         ["原片", "受扰输入", "暗区掩码", "弱修正图", "亮区高斯", "暗区高斯", "暗区轨迹半差", "正向残差引导"], rows, "positions_cases")
    atomic_json(FOLDER/"positions_cases.json", dict(first="dark_noise", second="bright_noise", group=key,
                counts=counts, seed=tab.seed, index=chosen, ids=[tab.meta["ids"][j] for j in chosen],
                protocol=json_hash(fidelity.common(tab)[1])))


def source_cases(tab):
    """按同一 120 档权重有无引导的四种结局各取首例，保留失败例。"""
    from scripts.research.local_reliability import source_check, strength

    group = strength.LABELS[source_check.VIT]
    names = [path.split("/")[1] for path in tab.meta["ids"][:10]]
    original = tab.load("raw", "clean")["output"]
    methods = ["raw", "direct20", "positive", "sibling_plain", "wide_positive", "direct120", "wide120"]
    records = {name: strength.record(tab, name, group) for name in methods}
    correct = {k: rec["scores"][source_check.VIT].eq(tab.labels) for k, rec in records.items()}
    changed = (records["raw"]["output"] != original).flatten(1).any(1)
    chosen, counts = choose(correct["wide120"], correct["direct120"], changed)
    rows = []
    for j in chosen:
        row = [(rgb(original[j]), names[int(tab.labels[j])] + f"  ·  #{j}", None)]
        for name in methods:
            rec = records[name]
            pred = names[int(rec["scores"][source_check.VIT][j])]
            rmse = float(rec["scores"]["rmse"][j])
            row.append((rgb(rec["output"][j]), f"{pred}   {rmse:.1f}", bool(correct[name][j])))
        rows.append(row)
    grid("ViT-Tiny 自身 PGD-20    |    同一模型加上引导后，哪些改对，哪些改错",
         "按最后两列分类对错的四种组合各取首例。列头数字依次表示权重档位和采样起点。图下为 ViT 预测与 RMSE，绿色判对，红色判错。",
         ["原片", "受扰输入", "20 / 20 普通", "20 / 20 引导", "120 / 20 普通", "120 / 20 引导",
          "120 / 120 普通", "120 / 120 引导"], rows, "source_cases")
    atomic_json(FOLDER/"source_cases.json", dict(first="wide120", second="direct120", group=source_check.GROUP,
                counts=counts, seed=tab.seed, index=chosen, ids=[tab.meta["ids"][j] for j in chosen],
                methods=methods, protocol=json_hash(strength.identity(tab))))


def source_plot():
    """区分换攻击来源和换读者，所有数字均为固定 PGD-20 的 200 张。"""
    def records(folder):
        with (p.DOC/"results"/folder/"summary.csv").open(encoding="utf-8", newline="") as stream:
            return {(r["source"], r.get("method", r.get("name"))): r for r in csv.DictReader(stream)}
    data = records("source_check")
    data.update(records("strength"))
    methods = [("raw", "受扰输入"), ("direct20", "配对 20 档"), ("positive", "20 档残差引导"),
               ("wide_positive", "120 档权重从 20 档引导"), ("direct120", "配对 120 档"), ("wide120", "120 档残差引导")]
    sources = ["resnet18", "vit_tiny_patch16"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    fig.subplots_adjust(left=.194, right=.98, top=.713, bottom=.18, wspace=.115)
    fig.text(.02, .91, "PGD-20    |    换读者和换攻击来源的区别", fontsize=16.5, weight="bold")
    fig.text(.02, .825, "每组 200 张相同原片。蓝条与右侧数字为受到攻击的分类器，橙色菱形为另一分类器读取同一幅图像的准确率。", color=GRAY, fontsize=10.5)
    for i, ax in enumerate(axes):
        style(ax)
        ax.set_title(["针对 ResNet-18 的攻击", "针对 ViT-Tiny 的攻击"][i], fontsize=12., weight="bold", loc="left", pad=12)
        ax.set_yticks(range(len(methods)), [t[1] for t in methods[::-1]] if i == 0 else [])
        ax.set_xlim(0, 1.225)
        ax.set_ylim(-.55, len(methods)-.45)
        ax.set_xticks([0., .25, .5, .75, 1.])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        for j, (m, _) in enumerate(methods[::-1]):
            row = data[sources[i], m]
            value = int(row[sources[i]])/200
            other = int(row[sources[1-i]])/200
            ax.barh(j, value, height=.49, color=BLUE)
            ax.scatter(other, j, marker="D", s=48, color="#E38128", edgecolors="white", linewidths=.7, zorder=4)
            ax.text(1.184, j, f"{value:.1%}", ha="right", va="center", fontsize=9.8)
        ax.axhline(2.5, color="#A5BCC8", lw=.8)
    fig.text(.02, .046, "两种权重均只用 ResNet-18 的 PGD-10 配对微调。下三行固定同一份 120 档权重，所有扩散路径均有 20 个反向时刻。", color=GRAY, fontsize=9.7)
    fig.savefig(FOLDER/"sources.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="只用归档的小表绘制比较图")
    args = parser.parse_args()
    setup()
    torch.set_num_threads(2)
    if not args.tables_only:
        tab = rep.Table("test")
        for select_mask in (True, False):
            examples(tab, masks=select_mask)
        field_cases(tab)
        source_cases(tab)
    summary()
    mechanism()
    field_compare()
    source_plot()
