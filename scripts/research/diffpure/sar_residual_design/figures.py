"""Comparison figures assembled exclusively from the locked scalar records and example subset."""

import argparse
import sys
from pathlib import Path

from plot import DOC, np, plt, rows, style

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

BASES = {"resnet18": "ResNet-18", "vit_tiny_patch16": "ViT", "mobilenet_v1": "MobileNet-v1",
         "vgg19": "VGG-19"}
ATTACK = {"pgd": "PGD-20", "fgsm": "FGSM", "autoattack": "AA"}
COLORS = ("#194563", "#c94e37", "#037e74", "#8663a1")


def comparison():
    summary = {r["method"]: r for r in rows("comparison/summary.csv") if r["budget"] == "8"}
    sp = {r["group"]: r for r in rows("comparison/specificity.csv")
          if r["method"] == "Q" and r["budget"] == "8" and r["scope"] in ("all", "source")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained",
                               gridspec_kw={"width_ratios": [1.17, 1]})
    a.set_title("识别与保真取舍", loc="left", pad=13, weight="bold")
    a.set_xlabel("平均逐图 RMSE（0 至 255 灰度，越低越好）")
    a.set_ylabel("来源分类器准确率（%）")
    a.grid(alpha=.18)
    a.set_axisbelow(True)
    a.scatter([float(r["rmse"]) for r in summary.values()], [float(r["accuracy"]) for r in summary.values()],
              s=24, c="#abc0ce", alpha=.8)
    for key, title, offset, c in [
        ("Q", "双权重 Q", (7, -18), 1), ("S", "强修 S", (4, 9), 0),
        ("B", "轻修 B", (5, -16), 0), ("input", "受扰输入", (7, 0), 0),
        ("variance", "双路补方差", (-55, 8), 2), ("shrink", "局部融合", (-7, 9), 2),
        ("bounded", "限幅恢复", (-33, 9), 2), ("native", "原生 DiffPure", (5, -12), 3)]:
        x, y = float(summary[key]["rmse"]), float(summary[key]["accuracy"])
        a.scatter(x, y, marker="o", s=54, c=COLORS[c], edgecolors="white", linewidths=.85, zorder=4)
        a.annotate(title, (x, y), offset, textcoords="offset points", color=COLORS[c], fontsize=10, weight="bold")
    a.set_ylim(-3, 104)
    a.set_xlim(3.9, max(23, float(summary["native"]["rmse"]) + 4))
    b.set_title("同一输出换读者后，差距落在哪里", loc="left", pad=13, weight="bold")
    b.set_xlabel("Q 相对 S 的准确率变化（百分点，95% 配对区间）")
    order = [*BASES, "all"]
    b.axvline(0, lw=1.1, color="#71879a")
    for j, (k, title) in enumerate([("source_change", "攻击来源分类器"), ("other_change", "其余三个分类器")]):
        values, low, high = (np.array([float(sp[i][k + f]) for i in order]) for f in ("", "_low", "_high"))
        y = np.arange(len(order))[::-1] + .12 - j * .24
        b.errorbar(values, y, xerr=[values - low, high - values], label=title, color=COLORS[j + 1],
                   lw=1.8, fmt="o", capsize=3)
        for val, lo, hi, level in zip(values, low, high, y):
            col, align = (lo - .4, "right") if j == 0 else (hi + .4, "left")
            b.text(col, level, f"{val:+.2f}", ha=align, va="center", fontsize=9, color=COLORS[j + 1])
    b.set_yticks(np.arange(len(order))[::-1], [*BASES.values(), "四来源平均"])
    b.set_xlim(-27.5, 6.6)
    b.set_ylim(-1, 4.6)
    b.grid(axis="y", alpha=.16)
    b.legend(ncol=2, frameon=False, loc="lower center", fontsize=10)
    fig.savefig(DOC / "comparison/outcomes.png", dpi=170, facecolor="white")
    plt.close(fig)


def attacks():
    records = rows("comparison/breakdown.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.9), layout="constrained", sharey=True)
    for ax, budget in zip(axes, ("8", "4")):
        table = {(r["method"], r["group"]): float(r["accuracy"]) for r in records
                 if r["budget"] == budget and r["scope"] == "condition"}
        keys = [f"{s}/{k}_{budget}_255" for s in BASES for k in ATTACK]
        methods = {"B": "轻修", "S": "强修", "Q": "双权重", "variance": "补方差", "shrink": "局部融合",
                   "native": "原生"}
        matrix = np.array([[table[m, key] for m in methods] for key in keys])
        ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set_title(f"预算 {budget}/255", loc="left", pad=12, weight="bold")
        ax.set_xticks(range(len(methods)), list(methods.values()), fontsize=10)
        ax.set_yticks(range(len(keys)), [a + "   " + b for a in BASES.values() for b in ATTACK.values()], fontsize=10)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                    color="white" if value > 60 else "#143550", fontsize=10)
        for k in (2.5, 5.5, 8.5):
            ax.axhline(k, color="white", lw=2)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(DOC / "comparison/conditions.png", dpi=165, facecolor="white")
    plt.close(fig)


def effects():
    table = rows("intervention/effects.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5), layout="constrained")
    for ax, budget in zip(axes, ("8", "4")):
        items = {r["group"]: r for r in table if r["budget"] == budget and r["scope"] in ("source", "all")}
        order = [*BASES, "all"]
        ax.set_title(f"预算 {budget}/255", loc="left", weight="bold", pad=12)
        for j, (key, label, color) in enumerate((("amplitude_pp", "幅度", COLORS[0]),
                                                ("layout_pp", "排列", COLORS[1]))):
            v, lo, hi = (np.array([float(items[r][key + suffix]) for r in order])
                         for suffix in ("", "_low", "_high"))
            y = np.arange(len(order))[::-1] + .16 - .32 * j
            ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", color=color, capsize=3, lw=2, label=label)
            for level, val, lower in zip(y, v, lo):
                ax.text(lower - .6, level, f"{val:+.2f}", ha="right", va="center", color=color, fontsize=10)
        ax.axvline(0, lw=1, color="#8192a2")
        ax.grid(axis="y", alpha=.15)
        ax.set_yticks(np.arange(len(order))[::-1], [*BASES.values(), "四来源平均"])
        ax.set_ylim(-1, 4.5)
        ax.set_xlim(-46, 6)
        ax.set_xlabel("对 Q 减 S 准确率变化的贡献（百分点，95% 配对区间）")
        ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.savefig(DOC / "intervention/components.png", dpi=170, facecolor="white")
    plt.close(fig)


def examples():
    from advpur.research.diffpure.sar_residual_design import cohort, compare, intervene, protocol as p

    _, plan, root = p.setup()
    meta = p.read(cohort.DOC / "cohort.json")
    data = intervene.records(root, plan)
    lock = p.read(cohort.DOC / "lock.json")
    selected = [(r, v["examples"][0]) for r, v in data.items() if v["examples"]]
    fig, axes = plt.subplots(len(selected), 8, figsize=(15.3, 2.25 * len(selected)), squeeze=False)
    names = ["原片 X", "受扰 A", "轻修 B", "强修 S", "重组 Q", "绝对误差", "幅度权重", "排列权重"]
    for i, (route, ex) in enumerate(selected):
        src, key = route.split("/")
        col = cohort.READERS.index(src)
        j = ex["index"]
        main = compare.load_results(root, "main", meta["routes"].index(route), lock)["images"]
        x, a, light, s, q, _, _ = ex["images"].numpy()
        strength, layout = ex["gates"].numpy()
        label = meta["classes"][meta["labels"][j]]
        views = [x, a, light, s, q, np.abs(q - x) * 255, strength, layout]
        for k, (ax, values) in enumerate(zip(axes[i], views)):
            opts = ("gray", 1) if k < 5 else ("inferno", 40) if k == 5 else ("viridis", 1)
            im = ax.imshow(values, cmap=opts[0], vmin=0, vmax=opts[1], interpolation="nearest")
            if k == 5:
                err_im = im
            if i == 0:
                ax.set_title(names[k], fontsize=12, weight="bold")
            if k == 0:
                ax.set_ylabel(BASES[src] + "\n" + ATTACK[key.split("_")[0]], rotation=0,
                              ha="right", va="center", fontsize=10, labelpad=8)
                ax.set_xlabel("真值 " + label, fontsize=10)
            if 1 <= k <= 4:
                item = main[("input", "B", "S", "Q")[k - 1]]
                pred = meta["classes"][int(item["pred"][j, col])]
                color = "#006a60" if pred == label else "#b03526"
                ax.set_xlabel(f"{pred}  /  {float(item['quality'][j, 0]):.2f}", color=color, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.subplots_adjust(top=.94, bottom=.12, left=.09, right=.99, wspace=.055, hspace=.26)
    fig.text(.09, .046, "图下方为来源分类器预测和 RMSE，红字为误判。图像灰度固定为 0 至 1。", size=10)
    for art, left, width, title in [(err_im, .62, .115, "|Q − X| × 255"), (im, .78, .19, "采用强修图的权重")]:
        cb = fig.colorbar(art, cax=fig.add_axes([left, .047, width, .014]), orientation="horizontal")
        cb.ax.set_title(title, fontsize=9, pad=3)
        cb.ax.tick_params(labelsize=8)
    fig.savefig(DOC / "intervention/cases.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("results", "examples"))
    style()
    if parser.parse_args().stage == "results":
        comparison()
        attacks()
    else:
        effects()
        examples()
