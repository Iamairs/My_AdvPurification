"""Plot a fixed example of the initial response with and without paired sign reversal."""

import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from advpur.common.config import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--font", default="Microsoft YaHei")
    args = p.parse_args()
    out = ROOT / args.trace / "spatial/noise_gap"
    plt.rcParams.update({"font.sans-serif": [args.font], "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.9))
    fig.subplots_adjust(
        left=0.13, right=0.96, top=0.845, bottom=0.15, wspace=0.07, hspace=0.1
    )
    for ax, title in zip(
        axes[0], ["真实输入扰动", "单次噪声差", "两份独立噪声平均", "正负噪声平均"]
    ):
        ax.set_title(title, fontsize=13, pad=10)
    for i, (key, title) in enumerate(
        [("clean", "干净图"), ("pgd", "PGD-20"), ("autoattack", "AutoAttack")]
    ):
        data = torch.load(out / f"example_{key}.pt", weights_only=True)
        fields = [data["truth"]] + [
            data["signals"][k] for k in ("single", "independent", "opposite")
        ]
        for ax, field in zip(axes[i], fields):
            im = ax.imshow(field[0, 0].numpy(), cmap="RdBu_r", vmin=-6, vmax=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#b8c2cc")
        axes[i, 0].set_ylabel(
            title, rotation=0, ha="right", va="center", labelpad=9, fontsize=12
        )
    fig.suptitle("正负加噪能抵消部分随机影响，干净图上仍有响应", y=0.97, fontsize=17)
    fig.text(
        0.54,
        0.918,
        "固定取测试清单第一张 "
        + data["ids"][0].split("/")[-1]
        + "。第一列给出答案，后三列只用当前输入。",
        ha="center",
        fontsize=11,
    )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.27, 0.09, 0.51, 0.018]),
        orientation="horizontal",
        extend="both",
    )
    fig.text(
        0.54,
        0.023,
        "单位为灰度级，仅显示长波变化。红色表示偏亮，蓝色表示偏暗。干净图理想情况下应全白。",
        ha="center",
        fontsize=10,
    )
    fig.savefig(out / "example.png", dpi=140)


if __name__ == "__main__":
    main()
