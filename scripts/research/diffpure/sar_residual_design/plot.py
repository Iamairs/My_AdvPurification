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


if __name__ == "__main__":
    style()
    screen()
