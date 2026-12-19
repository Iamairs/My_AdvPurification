"""Summarize complete clean/PGD pairs. No diffusion sampling."""

import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def summarize(root):
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    keys = meta["samples"]
    assert len(set(keys)) == len(keys) == 100
    with (root / "trace.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    pred = np.full((2, 100, 122), -1, int)
    labels = np.full(100, -1, int)
    ticks = np.full(122, -2, int)
    for r in rows:
        j = keys.index(r["sample"])
        side = ["clean", "pgd"].index(r["input"])
        s = int(r["step"])
        assert pred[side, j, s] == -1
        assert labels[j] in (-1, int(r["label"]))
        assert ticks[s] in (-2, int(r["model_t"]))
        labels[j] = int(r["label"])
        ticks[s] = int(r["model_t"])
        pred[side, j, s] = int(r["pred"])
    assert (pred >= 0).all() and (np.bincount(labels) == 10).all()
    c, a = pred == labels[None, :, None]
    assert c[:, 0].all() and not a[:, 0].any()
    clean, adv = c[:, -1], a[:, -1]

    def span(row):
        hits = np.where(row)[0] + 1
        runs = np.diff(np.where(~np.r_[False, row, False])[0]) - 1
        return (hits[0] if len(hits) else 0, hits[-1] if len(hits) else 0, runs.max())

    stats = np.array([span(r) for r in a[:, 1:-1]])
    first, last, longest = stats.T
    with (root / "per_pair.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sample",
                "class",
                "clean_final",
                "pgd_final",
                "first_correct_estimate",
                "last_correct_estimate",
                "longest_correct_run",
                "correct_estimates",
            ]
        )
        for j, k in enumerate(keys):
            w.writerow(
                [
                    k,
                    meta["classes"][labels[j]],
                    meta["classes"][pred[0, j, -1]],
                    meta["classes"][pred[1, j, -1]],
                    *stats[j],
                    a[j, 1:-1].sum(),
                ]
            )
    with (root / "per_step.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "model_t",
                "clean_correct",
                "pgd_correct",
                "pgd_correct_final_wrong",
                "pgd_wrong_final_correct",
            ]
        )
        for s, t in enumerate(ticks):
            w.writerow(
                [
                    s,
                    t,
                    c[:, s].sum(),
                    a[:, s].sum(),
                    (a[:, s] & ~adv).sum(),
                    (~a[:, s] & adv).sum(),
                ]
            )
    n = a[:, 1:-1].sum(0)
    print(
        "paired TT TF FT FF",
        [
            ((clean == u) & (adv == v)).sum().item()
            for u in [True, False]
            for v in [True, False]
        ],
    )
    print(
        "peak",
        n.argmax() + 1,
        n.max(),
        "failed but once/5/10/20 consecutive",
        [((longest >= r) & ~adv).sum().item() for r in [1, 5, 10, 20]],
    )
    print("failed first,last,longest", stats[~adv].tolist())
    print(
        "clean also wrong and same class",
        ((~clean) & (~adv) & (pred[0, :, -1] == pred[1, :, -1])).sum(),
    )
    print(
        "last estimate to final flips", (a[:, -2] & ~adv).sum(), (~a[:, -2] & adv).sum()
    )
    for s in (1, 20, 40, 60, 80, 100, 110, 120, 121):
        print(
            s,
            ticks[s],
            c[:, s].sum(),
            a[:, s].sum(),
            (a[:, s] & ~adv).sum(),
            (~a[:, s] & adv).sum(),
        )
    for l, name in enumerate(meta["classes"]):
        ix = labels == l
        print(name, clean[ix].sum(), adv[ix].sum(), (longest[ix] > 0).sum())
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(10, 8), height_ratios=[1, 1.3], layout="constrained"
    )
    for hits, col, title in [(c, "#15756e", "干净图"), (a, "#c2521d", "PGD 对抗图")]:
        ax.plot(range(1, 121), hits[:, 1:-1].sum(0), color=col, lw=2, label=title)
        ax.scatter(125, hits[:, -1].sum(), color=col)
        ax.text(126, hits[:, -1].sum(), str(hits[:, -1].sum()), va="center", color=col)
    ax.set(xlim=(0, 131), ylim=(0, 105), ylabel="认对的张数（共 100 张）")
    ax.set_xticks(
        [1, 20, 40, 60, 80, 100, 120, 125],
        ["1", "20", "40", "60", "80", "100", "120", "最终"],
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower left", ncol=2)
    ax.set_title(
        "原生 DiffPure   /   每次反向更新前，分类器能从估计图认出多少目标？",
        loc="left",
        weight="bold",
    )
    order = np.lexsort((first, -longest, ~adv))
    cmap = ListedColormap(["#eaded8", "#15756e"])
    bx.imshow(
        a[order, 1:-1],
        aspect="auto",
        interpolation="nearest",
        extent=[0.5, 120.5, 100, 0],
        cmap=cmap,
        vmin=0,
        vmax=1,
    )
    bx.imshow(
        adv[order, None],
        aspect="auto",
        interpolation="nearest",
        extent=[123, 127, 100, 0],
        cmap=cmap,
        vmin=0,
        vmax=1,
    )
    bx.axhline(adv.sum(), color="#162438", lw=1)
    bx.set(
        xlim=(0, 131),
        ylabel="每行一张受扰图",
        xlabel="反向采样顺序（左侧为开始，右侧为结束）",
    )
    bx.set_xticks(ax.get_xticks(), [x.get_text() for x in ax.get_xticklabels()])
    bx.set_title("绿色为认对，浅色为认错   /   横线以下为最终认错的样本", loc="left")
    fig.savefig(root / "trajectory.png", dpi=155)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
