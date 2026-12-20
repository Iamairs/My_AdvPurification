"""Aggregate fixed-input comparisons and display paired diagnostics. No fitting."""

import argparse, csv, json

from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from advpur.common.config import ROOT


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def grouped(rows, name):
    g = defaultdict(list)
    for row in rows:
        g[row[name]].append(row)
    return g


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scores(root, meta, include_teacher):
    result = []
    seen = set(meta["samples"])
    reference_ids = {}
    for tag, n, kinds in [
        ("val", 413, 2),
        ("test_0_40", 400, 3),
        ("sde_test_40_10", 100, 3),
        ("teacher_test_50_40", 400, 3),
        ("mixed_test_90_40", 400, 3),
        ("mobilenet_v1_test_0_40", 400, 3),
        ("vit_tiny_patch16_test_0_40", 400, 3),
        ("mixed_mobilenet_v1_test_90_40", 400, 3),
        ("mixed_vit_tiny_patch16_test_90_40", 400, 3),
    ]:
        if tag.startswith("teacher_") and not include_teacher:
            continue
        path = root / tag / "pred.csv"
        if not path.exists():
            continue
        rows = read(path)
        assert len(rows) == n * kinds
        groups = grouped(rows, "source")
        ids = [row["sample"] for row in groups["clean"]]
        assert len(groups) == kinds and len(set(ids)) == n
        if "mobilenet_" in tag or "vit_" in tag:
            subset = "mixed_test_90_40" if tag.startswith("mixed_") else "test_0_40"
            assert ids == reference_ids[subset]
        else:
            assert not seen.intersection(ids)
            seen.update(ids)
            reference_ids[tag] = ids
        for name in list(rows[0])[3:]:
            base = []
            now = []
            for key, g in groups.items():
                assert ids == [row["sample"] for row in g]
                y = col(g, "label")
                base.append(col(g, "base") == y)
                now.append(col(g, name) == y)
            for key, a, b in zip(
                [*groups, "all"], base + [np.all(base, 0)], now + [np.all(now, 0)]
            ):
                result.append(
                    dict(
                        set=tag,
                        input=key,
                        method=name,
                        n=n,
                        correct=b.sum(),
                        gain=(~a & b).sum(),
                        loss=(a & ~b).sum(),
                    )
                )
    save(root / "scores.csv", result)


def graph(root):
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    data = grouped(read(root / "source.csv"), "source")
    old, new = data["old"], data["new"]
    assert [r["sample"] for r in old] == [r["sample"] for r in new] and len(old) == 413
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["std_vs_smooth", "paired_detail_cos"],
        ["亮度变化与纹理起伏变化的方向", "纹理分支估计与真实平滑扰动的方向"],
    ):
        for g, color, name in [
            (old, "#26726f", "攻击 11 月版"),
            (new, "#bf542c", "攻击 12 月版"),
        ]:
            values = col(g, metric)
            ax.hist(
                values,
                bins=np.linspace(-1, 1, 41),
                alpha=0.68,
                color=color,
                label=f"{name}   中位数 {np.median(values):+.2f}",
            )
        ax.set(
            title=title,
            xlabel="余弦值（左边反向，右边同向）",
            ylabel="图像数",
            xlim=(-1, 1),
        )
        ax.axvline(0, lw=1, color="#25364f", ls="--")
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(
        "同一批 413 张验证图，同一起始扰动，同样的 PGD-10，只换攻击针对的分类器权重",
        fontsize=13,
    )
    fig.savefig(root / "source.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--include-teacher", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    graph(root / "spatial")
    scores(root / "spatial", meta, args.include_teacher)


if __name__ == "__main__":
    main()
