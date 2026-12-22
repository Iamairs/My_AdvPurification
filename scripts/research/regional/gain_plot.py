"""Draw the two routes on one fixed validation pair and show effect repeatability."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from train import config, pairs

from advpur.common.config import resolve_path
from advpur.research.regional.gain import GainRouter


def maps(root, cfg, val):
    ckpt = torch.load(root / "router.pt", map_location="cpu", weights_only=True)
    router = GainRouter(**ckpt["params"])
    f = val["features"]
    a = f[:, 1, 2].mean((-1, -2))
    index = (a - a.median()).abs().argmin().item()
    clean, pgd, _, sid = pairs(cfg, "val")[index]
    if (
        sid
        != json.loads((root / "intervene.json").read_text(encoding="utf8"))["ids"][
            index
        ]
    ):
        raise ValueError("Different example ID")
    fields = f[index]
    weights = router.allocations(fields, (128, 128), ckpt["beta"])
    gate = router(fields)[2].flatten()
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4), layout="constrained")
    for j, (x, label) in enumerate(zip([clean, pgd], ["Clean", "PGD10"])):
        axes[j, 0].imshow(x[0], cmap="gray", vmin=0, vmax=1)
        axes[j, 0].set_ylabel(label, fontsize=12, weight="bold")
        image = axes[j, 1].imshow(fields[j, 2], cmap="magma", vmin=0, vmax=0.6)
        for col, method in enumerate(["attention", "gain", "gated_attention"], 2):
            heat = axes[j, col].imshow(
                180 + 60 * weights[method][j, 0], cmap="RdBu_r", vmin=120, vmax=240
            )
        axes[j, -1].set_xlabel(f"Gate = {gate[j]:.3f}")
        for ax in axes[j]:
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, title in zip(
        axes[0],
        ["SAR input", "Suspicion A", "Attention T", "Net gain T", "Gated attention T"],
    ):
        ax.set_title(title, fontsize=12, pad=9)
    fig.colorbar(image, ax=axes[:, 1], shrink=0.8, aspect=28, ticks=[0, 0.3, 0.6])
    fig.colorbar(
        heat, ax=axes[:, 2:], shrink=0.8, aspect=28, ticks=[120, 150, 180, 210, 240]
    )
    fig.suptitle(f"{sid}    /    median PGD10 suspicion", fontsize=13)
    fig.savefig(root / "routes.png", dpi=155)
    print(sid, gate)


def repeatability(root):
    effects = torch.load(root / "repeat.pt", map_location="cpu", weights_only=True)
    first, *others = effects.values()
    avg = torch.stack(others).mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for i, (ax, title) in enumerate(zip(axes, ["Benefit on PGD10", "Cost on clean"])):
        x, y = first[:, i], avg[:, i]
        match = x * y > 0
        for good, color in [(True, "#107769"), (False, "#d97430")]:
            ix = match == good
            ax.scatter(
                x[ix],
                y[ix],
                s=15,
                alpha=0.6,
                color=color,
                edgecolors="none",
                label="Same sign" if good else "Opposite or zero",
            )
        ax.axhline(0, color="#444", lw=0.65)
        ax.axvline(0, color="#444", lw=0.65)
        ax.set_xlabel("Margin change, seed 9173")
        ax.set_title(
            f"{title}    /    {100 * match.float().mean():.1f}% same sign", fontsize=12
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Mean change, seeds 9175 and 9176")
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(root / "repeat.png", dpi=155)


if __name__ == "__main__":
    cfg = config()
    root = resolve_path(cfg["gain"]["output"])
    maps(root, cfg, torch.load(root / "val.pt", map_location="cpu", weights_only=True))
    repeatability(root)
