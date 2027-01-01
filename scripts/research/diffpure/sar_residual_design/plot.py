"""Render the fixed grid and direction comparison using the archived scalar results."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

DOC = Path(__file__).resolve().parents[4] / "docs/research/diffpure/sar_residual_design"


def rows(name):
    with (DOC / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun"):
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "axes.edgecolor": "#acb6c2", "axes.labelcolor": "#24374e", "text.color": "#162d46",
                         "xtick.color": "#24374e", "ytick.color": "#24374e", "font.size": 11})


def screen():
    grid = rows("screen/grid.csv")
    direction = rows("screen/direction.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1, 1.43]},
                             layout="constrained")
    ax, bx = axes
    ax.set_title("等幅反号对分类余量的影响", loc="left", pad=14, weight="bold")
    ax.axvline(0, color="#72869c", lw=1)
    names = ("all", "B_wrong_S_right", "B_right")
    for i, (key, color, label) in enumerate([("B", "#087d76", "轻修 B"), ("S", "#ad4935", "强修 S")]):
        sel = [next(r for r in direction if r["candidate"] == key and r["symmetric"] == "0"
                    and r["subset"] == g) for g in names]
        lo, mid, hi = (np.array([float(r[k]) for r in sel]) for k in ("low", "gap", "high"))
        y = np.arange(3)[::-1] + 0.12 - 0.24 * i
        ax.errorbar(mid, y, xerr=[mid - lo, hi - mid], capsize=3, color=color, lw=2, fmt="o", label=label)
        for x, j in zip(mid, y):
            ax.text(x, j + 0.115, f"{x:+.2f}", ha="center", va="bottom", color=color, size=10)
    ax.set_yticks([2, 1, 0], ["全部 100 张", "B 错 S 对 40 张", "B 对 59 张"])
    ax.set(xlim=(-22, 21), ylim=(-0.7, 2.6), xlabel="随机对照余量 − 实际余量（95% 配对区间）")
    ax.legend(frameon=False, ncol=2, loc="lower center")
    bx.set_title("固定权重下的分类与图像误差", loc="left", pad=14, weight="bold")
    for key, color, marker, label in (("texture", "#936cb1", "x", "均值和纹理（25 组）"),
                                      ("dual", "#087d76", "o", "幅度和排列（25 组）"),
                                      ("pixel", "#d4812c", "s", "普通像素插值"),
                                      ("tied", "#214775", "^", "幅度和排列共用权重")):
        sub = [r for r in grid if r["mode"] == key]
        x = [float(r["rmse"]) for r in sub]
        y = [100 * int(r["correct"]) / int(r["n"]) for r in sub]
        bx.plot(x, y, marker=marker, lw=1.3, markersize=6.5, label=label, color=color,
                ls="none" if len(sub) == 25 else "--" if key == "tied" else "-",
                markerfacecolor="none" if key == "dual" else color)
    bx.annotate("B", (5.8, 59), (8, 0), textcoords="offset points")
    bx.annotate("S", (21.68, 99), (-3, -15), textcoords="offset points")
    bx.set(xlabel="平均逐图 RMSE（0 至 255 灰度）", ylabel="来源分类准确率（%）", ylim=(56, 102))
    bx.set_axisbelow(True)
    bx.grid(alpha=0.18)
    bx.legend(frameon=False, loc="lower right")
    fig.savefig(DOC / "screen/validation.png", dpi=160, facecolor="white")
    plt.close(fig)


def validation():
    table = {r["name"]: r for path in ("supervision", "ablation", "matched")
             for r in rows("validation/" + path + ".csv")}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for panel in (ax, bx):
        panel.grid(alpha=.17)
        panel.set_axisbelow(True)
        panel.set_xlabel("平均逐图 RMSE（0 至 255 灰度）")
        panel.set_ylabel("ResNet-18 准确率（%）")
    ax.set_title("改变分类监督和损失权重", loc="left", pad=12, weight="bold")
    bx.set_title("同一动态监督下的结构对照", loc="left", pad=12, weight="bold")
    settings = [
        ("dual", "dynamic", "动态余量", "#087d76", "o"),
        ("dual", "fixed", "固定余量", "#cc6c26", "s"),
        ("dual", "upper", "原片完整余量", "#7b59a3", "x"),
        ("dual", "ce", "交叉熵", "#335787", "^"),
    ]
    structures = [(mode, "dynamic", title, color, mark) for mode, title, color, mark in (
        ("dual", "幅度和排列", "#087d76", "o"), ("texture", "均值和纹理", "#7b59a3", "x"),
        ("pixel", "普通像素", "#cc6c26", "s"), ("tied", "共享权重", "#335787", "^"))]
    for panel, groups in ((ax, settings), (bx, structures)):
        for mode, kind, title, color, mark in groups:
            runs = [table.get(f"standard_{mode}_{kind}_{w:g}") for w in (.3, 1, 3, 10, 30, 100)
                    if panel is ax or w >= 3]
            runs = [r for r in runs if r]
            x = [float(r["rmse"]) for r in runs]
            y = [100 * int(r["correct"]) / 413 for r in runs]
            panel.plot(x, y, lw=1.6, color=color, marker=mark, label=title, markersize=6,
                       markerfacecolor="white" if mark != "x" else color)
        panel.legend(loc="lower right", frameon=False)
    ax.scatter([5.799, 21.479], [24700 / 413, 40300 / 413], color="#253850", marker="D", s=26)
    ax.annotate("B", (5.799, 24700 / 413), (7, 0), textcoords="offset points")
    ax.annotate("S", (21.479, 40300 / 413), (-4, -16), textcoords="offset points")
    for w, offset in ((3, (-10, 11)), (10, (-36, 5)), (30, (-36, 5)), (100, (-16, 9))):
        r = table[f"standard_dual_dynamic_{w}"]
        bx.annotate(f"λ={w}", (float(r["rmse"]), 100 * int(r["correct"]) / 413),
                    offset, textcoords="offset points", fontsize=9, color="#08665c")
    bx.set_ylim(87.6, 98.8)
    fig.savefig(DOC / "validation/tradeoff.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    style()
    screen()
    if (DOC / "validation/matched.csv").exists():
        validation()
