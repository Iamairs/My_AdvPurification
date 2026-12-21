"""Plot signed brightness maps for typical changes in held-out prediction error."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from probe_trajectory_information import load_data, Probe, MASKS


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--font", default="Microsoft YaHei")
    args = p.parse_args()
    torch.set_num_threads(3)
    out = ROOT / args.trace / "spatial/trajectory_information"
    proto = json.loads((out / "protocol.json").read_text(encoding="utf8"))
    ids = proto["test"]["ids"]
    data = load_data(out, proto, "test")
    # Seed 61, same model as in the table. Choose PGD examples by signed error delta.
    payload = torch.load(out / "probe_61.pt", weights_only=True)
    assert payload["protocol"] == file_hash(out / "protocol.json")
    with (out / "scores.csv").open(encoding="utf8") as f:
        scores = {
            (r["sample"], r["probe"]): float(r["error"])
            for r in csv.DictReader(f)
            if r["split"] == "test" and r["seed"] == "61" and r["source"] == "pgd"
        }
    order = sorted(
        range(len(ids)), key=lambda i: scores[ids[i], "C"] - scores[ids[i], "B"]
    )
    chosen = [order[int(q * (len(ids) - 1))] for q in (0.1, 0.5, 0.9)]
    values = ((data["features"] - payload["mean"]) / payload["std"])[
        :2, chosen
    ].flatten(0, 1)
    models = torch.nn.ModuleDict({k: Probe() for k in MASKS})
    models.load_state_dict(payload["weights"])
    predictions = {
        k: models[k](values * torch.tensor(MASKS[k]).view(1, -1, 1, 1)).view(
            2, 3, 128, 128
        )
        for k in ("B", "C")
    }
    plt.rcParams.update({"font.sans-serif": [args.font], "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 5, figsize=(12, 8.2))
    fig.subplots_adjust(
        left=0.13, right=0.96, bottom=0.14, top=0.83, hspace=0.14, wspace=0.08
    )
    titles = [
        "真实额外变化",
        "只看首尾",
        "加入中间过程",
        "干净图 · 只看首尾",
        "干净图 · 加入中间",
    ]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=12, pad=10)
    for row, i in enumerate(chosen):
        goal = data["target"][1, i, 0]
        b, c = [predictions[k][:, row] for k in ("B", "C")]
        for k, field in zip(("B", "C"), (b[1], c[1])):
            assert (
                abs((field - goal).square().mean().sqrt().item() - scores[ids[i], k])
                < 0.0001
            )
        for ax, field in zip(axes[row], (goal, b[1], c[1], b[0], c[0])):
            im = ax.imshow(field.numpy(), cmap="RdBu_r", vmin=-3, vmax=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c6cbd1")
        a, d = (scores[ids[i], k] for k in ("B", "C"))
        label = ids[i].split("/")[-1].split(".")[0]
        axes[row, 0].set_ylabel(
            f"{label}\n误差\n{a:.2f} → {d:.2f}",
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
            fontsize=11,
        )
    fig.suptitle("中间预测能帮忙找出整片偏亮或偏暗的区域吗？", fontsize=18, y=0.975)
    fig.text(
        0.54,
        0.904,
        "前三列看 PGD 图，预测越像第一列越好。后两列看同一张干净图，越白越好。",
        ha="center",
        fontsize=12,
    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.26, 0.088, 0.54, 0.019]),
        orientation="horizontal",
        extend="both",
    )
    bar.ax.tick_params(labelsize=9)
    fig.text(
        0.53,
        0.024,
        "蓝色表示偏暗，红色表示偏亮，单位为灰度级。按加入中间过程后的误差变化取第 10、50、90 百分位。",
        ha="center",
        fontsize=10,
    )
    fig.savefig(out / "maps.png", dpi=150)
    print([ids[i] for i in chosen])


if __name__ == "__main__":
    main()
