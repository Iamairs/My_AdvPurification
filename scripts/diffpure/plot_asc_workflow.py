"""Draw the ASC-supervised DiffPure workflow for the thesis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


ROOT = Path(__file__).resolve().parents[2]
INK = "#17324D"
MUTED = "#4D6475"
TEAL = "#1A7069"
PURPLE = "#62459C"
PALE_BLUE = "#EDF4FA"
PALE_TEAL = "#E8F5F1"
PALE_PURPLE = "#F2EDF8"


def render(directory: Path, font: FontProperties) -> None:
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "mstar-asc-diffpure"})
    figure = plt.figure(figsize=(12, 8.7), facecolor="white")
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, 160), ylim=(116, 0))
    ax.axis("off")

    def label(x, y, value, size=10.4, *, color=INK, align="left"):
        ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color, fontproperties=font)

    def frame(x, y, width, height, *, face, edge, rounded=1.25, line=0.9):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                                   boxstyle=f"round,pad=0,rounding_size={rounded}",
                                   facecolor=face, edgecolor=edge, linewidth=line))

    def box(x, y, width, height, title, detail, *, kind="data"):
        face, edge = {"data": (PALE_BLUE, "#91A9BA"), "asc": (PALE_TEAL, "#8BB8AF"),
                      "weights": (PALE_PURPLE, "#AD9AC8")}[kind]
        frame(x, y, width, height, face=face, edge=edge)
        center = x + width / 2
        label(center, y + height * 0.34, title, 12.3, align="center")
        label(center, y + height * 0.69, detail, 9.6, color=MUTED, align="center")

    def arrow(*points, color=MUTED, dashed=False):
        path = PlotPath(points, [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", color=color, linewidth=1.2,
                                    mutation_scale=10, linestyle=(0, (4, 3)) if dashed else "-",
                                    joinstyle="round", capstyle="round", zorder=3))

    frame(3, 4, 154, 73, face="#FCFDFE", edge="#CBD8E0", rounded=2)
    frame(3, 84, 154, 28, face="#FCFDFE", edge="#CBD8E0", rounded=2)
    label(7, 10, "（a）构建散射点标签并微调扩散网络", 17)
    label(151, 10, "以 MSTAR 扩散先验初始化 U-Net", 10, color=MUTED, align="right")
    label(8, 17, "离线生成标签  ·  train / val", 10.6, color=TEAL)

    box(8, 21, 29, 11, "干净 Phoenix 复数图", "原始幅度与相位", kind="asc")
    box(44, 21, 31, 11, "点 RELAX 拟合", r"24 个点，固定 $\alpha=0$", kind="asc")
    box(82, 21, 30, 11, "坐标对齐与热图生成", "转置、缩放、高斯栅格化", kind="asc")
    box(120, 21, 29, 11, "参考散射点热图", r"按样本 ID 配对  $H$", kind="asc")
    for left, right in ((37, 44), (75, 82), (112, 120)):
        arrow((left + 0.7, 26.5), (right - 0.7, 26.5), color=TEAL)

    label(8, 38, "扩散训练  ·  随机时刻加噪和恢复", 10.6)
    box(8, 42, 29, 12, "MSTAR 训练图", "默认干净图，可选配对扰动图")
    box(43, 42, 23, 12, "前向加噪", r"随机抽取 $t$ 得到 $x_t$")
    box(72, 42, 23, 12, "扩散 U-Net", "预测噪声和方差")
    box(101, 42, 21, 12, "预测恢复图", r"卷积头预测热图 $\hat H$", kind="asc")
    box(128, 42, 21, 12, "散射点损失", r"比较 $\hat H$ 和 $H$", kind="asc")
    for left, right in ((37, 43), (66, 72), (95, 101), (122, 128)):
        arrow((left + 0.6, 48), (right - 0.6, 48))
    arrow((134.5, 32.8), (134.5, 36), (138.5, 36), (138.5, 41.2), color=TEAL)

    box(43, 62, 29, 10, "扩散损失", "噪声预测及方差项")
    box(81, 62, 31, 10, "训练总损失",
        r"$\mathcal{L}_{\mathrm{diff}} + 0.1\,\mathcal{L}_{\mathrm{ASC}}$", kind="weights")
    box(120, 62, 29, 10, "更新 U-Net 与卷积头", "保存 U-Net 的 EMA 权重", kind="weights")
    arrow((83.5, 54.6), (83.5, 57.3), (57.5, 57.3), (57.5, 61.3))
    arrow((138.5, 54.6), (138.5, 59), (96.5, 59), (96.5, 61.3), color=TEAL)
    arrow((72.7, 67), (80.3, 67))
    arrow((112.7, 67), (119.3, 67), color=PURPLE)

    label(7, 90, "（b）推理与测试", 17)
    arrow((134.5, 72.6), (134.5, 80.5), (83.5, 80.5), (83.5, 96.1), color=PURPLE, dashed=True)
    label(86, 91.6, "加载微调后的 U-Net EMA 权重", 9.8, color=PURPLE)
    box(8, 97, 28, 11, "待净化灰度图", "原尺寸 128 × 128")
    box(42, 97, 22, 11, "前向加噪", "噪声时刻 120")
    box(70, 97, 27, 11, "反向 VP-SDE", "DiffPure 反向求解", kind="weights")
    box(103, 97, 18, 11, "净化图", "原尺寸输出")
    box(127, 97, 22, 11, "ResNet-18", "输出目标类别")
    for left, right in ((36, 42), (64, 70), (97, 103), (121, 127)):
        arrow((left + 0.6, 102.5), (right - 0.6, 102.5))

    directory.mkdir(parents=True, exist_ok=True)
    svg_path = directory / "asc_diffpure_workflow.svg"
    figure.savefig(svg_path, metadata={"Date": None})
    svg = svg_path.read_text(encoding="utf-8")
    svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8", newline="\n")
    figure.savefig(directory / "asc_diffpure_workflow.png", dpi=320)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/methods/diffpure/figures")
    parser.add_argument("--font", type=Path, help="Path to a Chinese font file")
    args = parser.parse_args()
    font_path = args.font or findfont(
        FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei"]),
        fallback_to_default=False,
    )
    render(ROOT / args.out, FontProperties(fname=font_path))


if __name__ == "__main__":
    main()
