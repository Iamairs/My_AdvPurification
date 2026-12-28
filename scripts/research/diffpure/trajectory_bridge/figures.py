"""Rebuild the diagnostic figures using only the UTF-8 result tables."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

import pair_tables as pt

TAB = pt.DOC/"tables"
FIG = pt.DOC.parent/"figures"
NAVY = "#17314B"
BLUE = "#2667A4"
TEAL = "#007D73"
ORANGE = "#C95628"
GREY = "#52677C"
LINE = "#CFDCE7"
font = Path(os.environ.get("ADVPUR_CN_FONT", "C:/Windows/Fonts/msyh.ttc"))
if font.is_file():
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
else:
    family = "Noto Sans CJK SC"
plt.rcParams.update({"font.family": family, "font.size": 11.5, "axes.unicode_minus": False,
                     "text.color": NAVY, "axes.labelcolor": GREY, "axes.edgecolor": LINE,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
                     "axes.titlepad": 12, "xtick.major.size": 0, "ytick.major.size": 0,
                     "legend.frameon": False, "legend.fontsize": 10.5, "figure.dpi": 120})


def canvas(title, subtitle):
    fig, grid = plt.subplots(2, 2, figsize=(15, 10))
    fig.subplots_adjust(left=.077, right=.97, top=.818, bottom=.125, wspace=.23, hspace=.51)
    fig.text(.046, .928, title, size=23, weight="bold", color=NAVY)
    fig.text(.047, .877, subtitle, size=12, color=GREY)
    for ax in grid.flatten():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINE, alpha=.72, lw=.8)
        ax.tick_params(pad=6)
    return fig, grid.flatten()


def save(fig, name, footer):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.text(.046, .028, footer, color=GREY, fontsize=11)
    fig.savefig(FIG/(name+".png"), dpi=155, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def pick(rows, **conditions):
    matched = [r for r in rows if all(r[k] == str(v) for k, v in conditions.items())]
    if len(matched) != 1:
        raise ValueError(f"{conditions} has {len(matched)} matches")
    return matched[0]


def lines(ax, x, y, label, color, marker="o", style="-"):
    ax.plot(x, y, color=color, label=label, lw=2.3, marker=marker, markersize=6.5,
            markeredgecolor="white", linestyle=style)


def mechanism():
    root = TAB/"dev"
    energy, signs, reads = [pt.csv_rows(root/(k+".csv")) for k in
                            ("energy", "signs", "normalization")]
    fig, (a, b, c, d) = canvas("为什么扰动影响减弱，净化图却未必更接近原片？",
        "MSTAR SOC  ·  253 张开发原片  ·  A、B、D 读取当前 ResNet-18 的固定 PGD-10 输入，C 读取干净图")
    a.set_title("A    40 档，恢复后两路图像的差异", loc="left")
    steps = [1, 5, 10, 15, 20]
    for tag, name, color in (("bridge75_40", "普通桥", BLUE), ("roll75_40", "纠偏桥", ORANGE)):
        rows = [pick(energy, model=tag, route="pgd", step=i) for i in steps]
        for k, suffix, marker, style in (("output_gap", "两路差", "o", "-"), ("clean_rmse", "干净误差", "s", "--")):
            lines(a, steps, [float(r[k]) for r in rows], name+" · "+suffix, color, marker, style)
    a.set_xticks(steps)
    a.set_xlabel("反向更新次数")
    a.set_ylabel("灰度 RMS")
    a.legend(ncol=2, loc="best", columnspacing=1.1)
    b.set_title("B    40 档末图，纠偏桥相对普通桥的变化", loc="left")
    base, roll = [pick(energy, model=name+"_40", route="pgd", step=20) for name in ("bridge75", "roll75")]
    delta = [float(roll[k])-float(base[k]) for k in ("clean", "response", "interaction", "observed")]
    b.bar(np.arange(4), delta, color=[ORANGE, TEAL, TEAL, NAVY], width=.57)
    for i, v in enumerate(delta):
        b.text(i, v+(.7 if v >= 0 else -.7), f"{v:+.2f}", ha="center",
               va="bottom" if v >= 0 else "top", weight="bold")
    b.set_ylim(-9, 21)
    b.axhline(0, color=GREY, lw=1)
    b.set_xticks(range(4), ["干净误差项", "输入响应项", "交叉项", "受扰总误差"])
    b.set_ylabel("均方误差差值（灰度²）")
    c.set_title("C    120 档原先验，平均图与单条路径", loc="left")
    rows = [r for r in signs if r["model"] == "prior_120" and r["route"] == "clean"]
    xs = [100*float(r["weight"]) for r in rows]
    if xs != [0, 25, 50, 75, 100]:
        raise ValueError("Missing sign comparison")
    for reader, name, color in (("res", "当前 ResNet-18", BLUE), ("other", "旧 ResNet-18", ORANGE)):
        ys = [50*(int(r[reader+"_plus"])+int(r[reader+"_minus"]))/int(r["n"]) for r in rows]
        lines(c, xs, ys, name, color)
    c.set_xlabel("从均值图到两张单路径图的插值比例（%）")
    c.set_ylabel("两条路径各自判对率的均值（%）")
    c.set_xticks(xs)
    c.set_ylim(0, 106)
    c.legend(loc="lower right")
    d.set_title("D    纠偏桥，只更新输入标准化能恢复多少判别能力？", loc="left")
    x = np.arange(3)
    variants = (("old", "原 MLP", BLUE), ("standardized", "只换均值和标准差", ORANGE),
                ("new", "重新拟合", TEAL))
    for i, (variant, label, color) in enumerate(variants):
        vals = [int(pick(reads, model=f"roll75_{t}", route="pgd")[variant])
                for t in (20, 40, 120)]
        points = x+(i-1)*.27
        d.bar(points, vals, color=color, width=.24, label=label)
        for v, pos in zip(vals, points):
            d.text(pos, v+4, str(v), ha="center", size=11)
    d.set_ylim(0, 315)
    d.set_yticks([0, 50, 100, 150, 200, 250])
    d.set_xticks(x, ["20 档", "40 档", "120 档"])
    d.set_ylabel("首步语义参考判对数")
    d.legend(loc="upper left", ncol=3, columnspacing=1.1)
    if {r["n"] for r in energy+signs+reads} != {"253"}:
        raise ValueError("Wrong validation partition")
    save(fig, "development", "A、B 的输出均取校正前的正反均值。两路使用相同噪声，分别输入原片和受扰图。D 中首步始终使用 100 和 180 档，横轴为恢复模型的微调档位。")


def test_summary():
    plan = pt.read(pt.DOC/"test_plan.json")["chosen"]
    groups = [
        ("test", "prior_180_single", "fit", "原方案 · 180 档"),
        ("test", "bridge75_40", plan["method"], "普通桥 · 40 档"),
        ("test", plan["model"], plan["method"], "纠偏桥 · 40 档"),
        ("single_test", "bridge75_120_single", "fit", "普通桥 · 120 档单路径"),
        ("single_test", "roll75_120_single", "fit", "纠偏桥 · 120 档单路径"),
        ("single_test", "direct75_120_single", "fit", "直接配对 · 120 档单路径"),
        ("detail", "roll75_20", "q50", "纠偏桥 · 20 档"),
        ("detail", "direct75_20", "q50", "直接配对 · 20 档"),
        ("detail", "direct75_20", "input_q50", "同一参考 · 直接校正输入")]
    tables, readers = {}, {}
    for split in ("test", "single_test", "detail", "matched_single"):
        tables[split] = pt.csv_rows(TAB/split/"summary.csv")
        readers[split] = pt.csv_rows(TAB/split/"readers.csv")
    external = pt.csv_rows(TAB/"external.csv")
    specs = ["干净准确率", "受扰准确率", "严格纠正率", "整图 RMSE", "结构相似度", "外部同图", "外部自身", "外部严格纠正"]
    colors = [BLUE, BLUE, TEAL, ORANGE, TEAL, BLUE, BLUE, TEAL]
    fig = plt.figure(figsize=(16.4, 12.7), facecolor="white")
    fig.text(.035, .946, "分类、同一实例保真与跨模型可用性", size=24, weight="bold")
    fig.text(.036, .905, "MSTAR SOC  ·  2425 张原片  ·  所有分类器冻结  ·  两种受扰输入均来自既有分类器固定缓存", size=13, color=GREY)
    positions = np.linspace(.253, .928, len(specs))
    for idx, attack in enumerate(("pgd", "autoattack")):
        title = "PGD-20" if not idx else "AutoAttack"
        y = .844-idx*.396
        fig.text(.038, y, title+"   /   8 级灰度预算", size=16, color=NAVY, weight="bold")
        for j, name in enumerate(specs):
            fig.text(positions[j], y, name, size=11.2, color=GREY, ha="center")
        for i, (split, tag, method, label) in enumerate(groups):
            rt = "res8_"+attack
            query = dict(model=tag, route=rt, method=method)
            row = pick(tables[split], **query)
            clean = pick(tables[split], model=tag, route="clean", method=method)
            result = pick(readers[split], **query, reader="res")
            other = pick(external, model=tag, method=method, attack=attack)
            n = int(row["n"])
            if n != 2425 or int(other["exposures"]) != 4*n:
                raise ValueError("Wrong number of test chips")
            values = [100*int(clean["res"])/n, 100*int(row["res"])/n,
                      100*int(result["strict"])/int(result["damaged"]), float(row["rmse"]), float(row["ssim"]),
                      25*sum(int(row[k]) for k in ("mob", "vit", "swin", "vgg"))/n,
                      float(other["hit_pp"]), 100*int(other["strict"])/int(other["damaged"])]
            center = y-.031-i*.036
            fig.text(.038, center, label, size=11.5, ha="left", va="center",
                     weight="bold" if i in (0, 2, 7) else "normal")
            for j, val in enumerate(values):
                intensity = val/30 if j == 3 else val if j == 4 else val/100
                color = colors[j]
                rect = plt.Rectangle((positions[j]-.047, center-.016), .094, .032,
                                     color=color, alpha=.035+.31*min(1., intensity), lw=0,
                                     transform=fig.transFigure, zorder=-1)
                fig.add_artist(rect)
                text = f"{val:.2f}" if j == 3 else f"{val:.4f}" if j == 4 else f"{val:.2f}%"
                fig.text(positions[j], center, text, size=11.3, va="center", ha="center")
    for y, line in zip((.084, .055, .026), (
            "前五列使用当前 ResNet-18 及其自身来源。严格纠正率以原片判对且受扰判错的图为分母，要求判回、特征更近、五项图像指标都改善。",
            "外部同图用四个外部模型读取同一份 ResNet 来源净化图。外部自身用四个模型分别读取自身来源图。外部严格纠正按四路受损读数合计。",
            "180、120 档用原特征校正。40 档用中位数容差强校正。20 档和直接校正输入用中位数容差，各自校准。橙色列越低越好，其余列越高越好。")):
        fig.text(.037, y, line, size=11.3, color=GREY)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/"comparison.png", dpi=150, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figures", nargs="+", choices=("development", "comparison"))
    for name in p.parse_args().figures:
        {"development": mechanism, "comparison": test_summary}[name]()
