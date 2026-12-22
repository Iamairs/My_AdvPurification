"""Audit the paired regional controls without invoking the purifier or classifier."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adaptive_plot import style
from adaptive_protocol import read
from train import config
from vp_select import check_files
from zone_eval import read_baseline

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path

LABELS = {
    "uniform": "等平均时刻均匀",
    "same_power": "等前向方差均匀",
    "center": "固定高斯居中",
    "template": "训练图平均模板",
    "rotated": "注意力旋转 180°",
    "shift": "注意力平移半幅",
}
METRICS = ["clean", "pgd", "autoattack", "all"]


def read_pairs(cfg, root):
    meta = read(root / "protocol.json")
    seeds = meta["seeds"]
    check_files(
        root,
        [
            "protocol.json",
            "paired.csv",
            "counts.csv",
            "accuracy.csv",
            *[f"pred_{seed}.csv" for seed in seeds],
        ],
    )
    base = resolve_path(cfg["adaptive"]["output"]) / "primary"
    if (
        len(meta["ids"]) != 2225
        or seeds not in ([8741], [8741, 8742, 8743])
        or meta["views"] != METRICS[:3]
        or set(meta["methods"]) != {"attention", *LABELS}
        or meta["parent_sha"] != file_hash(base / "protocol.json")
        or meta["config"] != cfg
    ):
        raise ValueError("Expected the locked position study")
    records = []
    for seed in seeds:
        df, digest = read_baseline(base, seed, cfg["position"])
        if meta["parent_predictions"][str(seed)] != digest:
            raise ValueError("Different baseline")
        records.extend((df, pd.read_csv(root / f"pred_{seed}.csv")))
    obs = pd.concat(records, ignore_index=True)
    keys = ["method", "seed", "sample", "view"]
    expected = pd.MultiIndex.from_product(
        (meta["methods"], seeds, meta["ids"], meta["views"]), names=keys
    )
    if (
        len(obs) != len(expected)
        or not obs.set_index(keys).index.is_unique
        or len(expected.difference(obs.set_index(keys).index))
        or obs.groupby("sample").label.nunique().max() != 1
        or (obs.correct != (obs.label == obs.pred)).any()
    ):
        raise ValueError("Invalid paired observations")
    w = obs.pivot(index=keys[:-1], columns="view", values="correct")[meta["views"]]
    w["all"] = w.min(axis=1)
    counts = w.groupby(["method", "seed"]).sum()
    ref = pd.read_csv(root / "counts.csv", index_col=["method", "seed"])
    pd.testing.assert_frame_equal(counts, ref, check_names=False, check_exact=True)
    acc = 100 * w.groupby("method").mean()
    ref = pd.read_csv(root / "accuracy.csv", index_col="method")
    np.testing.assert_allclose(acc, ref.loc[acc.index, METRICS], rtol=0, atol=1e-10)
    pairs = pd.read_csv(root / "paired.csv")
    tab = pairs[(pairs.method == "attention") & (pairs.view == "all")].set_index("ref")
    return w, acc, tab, seeds


def tables(w, tab, seeds, out):
    by_seed, classes, stability = [], [], []
    actual = w.loc["attention", "all"].unstack("seed")[seeds]
    for tag in LABELS:
        other = w.loc[tag, "all"].unstack("seed")[seeds]
        delta = actual - other
        wins, losses = (delta > 0).sum(), (delta < 0).sum()
        diff = delta.mean(axis=1)
        base = tab.loc[tag]
        if (
            base.wins_total != wins.sum()
            or base.losses_total != losses.sum()
            or abs(100 * diff.mean() - base.delta_pp) > 1e-9
        ):
            raise ValueError("Mismatched net effects")
        for seed in seeds:
            by_seed.append(
                [tag, seed, len(delta), wins[seed], losses[seed], delta[seed].sum()]
            )
        stability.append(
            [
                tag,
                len(delta),
                len(seeds),
                int((delta > 0).all(axis=1).sum()),
                int((delta < 0).all(axis=1).sum()),
                int((actual == 1).all(axis=1).sum()),
                int((other == 1).all(axis=1).sum()),
            ]
        )
        cats = diff.index.str.split("/").str[1]
        for name in sorted(set(cats)):
            mask = cats == name
            classes.append(
                [
                    tag,
                    name,
                    int(mask.sum()),
                    diff[mask].sum(),
                    100 * diff[mask].mean(),
                    100 * diff[~mask].mean(),
                ]
            )
    pd.DataFrame(by_seed, columns=["ref", "seed", "n", "wins", "losses", "net"]).to_csv(
        out / "per_seed.csv", index=False
    )
    pd.DataFrame(
        stability,
        columns=[
            "ref",
            "n",
            "seeds",
            "win_every_seed",
            "loss_every_seed",
            "attention_correct_every_seed",
            "reference_correct_every_seed",
        ],
    ).to_csv(out / "stability.csv", index=False)
    pd.DataFrame(
        classes,
        columns=["ref", "class", "n", "mean_net", "delta_pp", "leave_class_out_pp"],
    ).to_csv(out / "by_class.csv", index=False)


def plot(tab, acc, seeds, dest):
    style()
    bold = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    if bold.is_file():
        fonts.fontManager.addfont(bold)
    fig, ax = plt.subplots(figsize=(10.4, 5.15))
    fig.subplots_adjust(top=0.704, bottom=0.209, left=0.365, right=0.717)
    fig.text(
        0.038,
        0.904,
        "控制中心位置或加噪方差后，逐图注意力还能提高多少？",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.038,
        0.832,
        f"逐图注意力三路全对 {acc.loc['attention', 'all']:.2f}%    ·    同一批 2,225 张    ·    {len(seeds)} 个种子    ·    9 次 DDIM    ·    绿色为三项主要对照",
        fontsize=11,
        color="#435870",
    )
    for x, label in [
        (0.040, "对照方法"),
        (0.242, "三路全对"),
        (0.392, "逐图注意力的增量（百分点）"),
        (0.749, "平均增量及 95% 区间"),
    ]:
        fig.text(x, 0.75, label, fontsize=10.5, weight="bold", color="#34556b")
    ax.axvline(0, lw=0.9, color="#7a8d9e")
    for i, (tag, name) in enumerate(LABELS.items()):
        row = tab.loc[tag]
        color = "#116b62" if tag in ("rotated", "template", "same_power") else "#4c6c90"
        if i % 2 == 0:
            ax.axhspan(
                i - 0.46,
                i + 0.46,
                xmin=-0.94,
                xmax=1.72,
                fc="#f0f5f7",
                clip_on=False,
                zorder=0,
            )
        ax.plot([row.lo_30, row.hi_30], [i, i], lw=2.4, c=color, solid_capstyle="round")
        ax.scatter(row.delta_pp, i, s=48, c=color, zorder=3)
        for x, label in [
            (-0.923, name),
            (-0.319, f"{acc.loc[tag, 'all']:.2f}%"),
            (1.09, f"{row.delta_pp:+.2f}    [{row.lo_30:.2f}, {row.hi_30:.2f}]"),
        ]:
            ax.text(
                x,
                i,
                label,
                transform=ax.get_yaxis_transform(),
                va="center",
                color="#253d50",
                fontsize=10.5,
            )
    ax.set_ylim(len(LABELS) - 0.5, -0.5)
    ax.set_xlim(-0.3, 8.6)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    fig.text(
        0.039,
        0.064,
        "同一 ID 的干净、PGD 和 AutoAttack 均正确才计入。按类别内 30° 方位组重采样，区间未做多重比较校正。",
        fontsize=9.6,
        color="#50677c",
    )
    fig.savefig(dest, dpi=172, facecolor="white")
    plt.close(fig)


def main():
    cfg = config()
    root = resolve_path(cfg["position"]["output"]) / "primary"
    w, acc, tab, seeds = read_pairs(cfg, root)
    out = root / "audit"
    out.mkdir(exist_ok=True)
    tables(w, tab, seeds, out)
    plot(tab, acc, seeds, out / "effects.png")
    files = [root / "SHA256SUMS", *sorted(out.glob("*.csv")), out / "effects.png"]
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{file_hash(f)}  {Path('..') / f.name if f.parent == root else f.name}\n"
            for f in files
        ),
        encoding="utf8",
    )
    print(len(w) * 3, "verified classifications")
    print(tab[["delta_pp", "lo_30", "hi_30"]].round(3).to_string())


if __name__ == "__main__":
    main()
