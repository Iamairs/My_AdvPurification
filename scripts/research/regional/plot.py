"""Show fixed PGD samples near three quantiles of localization quality."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from study import data, model
from train import config

from advpur.common.config import resolve_path
from advpur.research.regional import energy
from advpur.research.regional.routing import RegionalPurifier, attention


@torch.no_grad()
def main():
    cfg = config()
    r = cfg["regional"]
    out = resolve_path(r["output"])
    seed = r["seeds"][0]
    net, _ = model(cfg, seed)
    clf, views, _, ids, _ = data(cfg, "test")
    frame = pd.read_csv(out / "test_maps.csv")
    rows = frame[(frame.seed == seed) & (frame.view == "pgd")].sort_values("a_corr")
    ix = [
        ids.index(rows.iloc[round(q * (len(rows) - 1))]["sample"])
        for q in (0.1, 0.5, 0.9)
    ]
    x, ref = views["pgd"][ix].cuda(), views["clean"][ix].cuda()
    _, maps = RegionalPurifier(net)(x, return_maps=True)
    fig, axes = plt.subplots(3, 6, figsize=(13.3, 7.2), layout="constrained")
    series = [
        ("Observed", x, "gray", 0, 1),
        ("SAR S", maps["S"], "magma", 0, 1),
        ("ResNet attention", attention(clf, x), "magma", 0, 1),
        ("Estimated A", maps["A"], "viridis", 0, 1),
        ("Paired energy", energy(x - ref), "viridis", 0, 1),
        ("Joint strength", maps["T"], "coolwarm", 0.4, 1),
    ]
    for j, (title, field, cmap, lo, hi) in enumerate(series):
        axes[0, j].set_title(title, fontsize=12)
        for i, index in enumerate(ix):
            ax = axes[i, j]
            im = ax.imshow(
                field[i, 0].cpu(), vmin=lo, vmax=hi, cmap=cmap, interpolation="nearest"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                label, sid = ids[index].split("/")[1:]
                ax.set_ylabel(
                    f"{label} / {sid[:-4]}\n"
                    + r"$\rho$"
                    + f" = {rows.loc[rows['sample'] == ids[index], 'a_corr'].iloc[0]:.2f}"
                )
        fig.colorbar(im, ax=axes[:, j], orientation="horizontal", pad=0.02, aspect=25)
    fig.savefig(out / "maps.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
