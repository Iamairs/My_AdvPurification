"""Plot bright and dark contrast distributions for one recorded look comparison."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.research.diffpure.aspect_profile import profile_update
from advpur.research.diffpure.bias import box

from decompose_bias import saved
from eval_bias import load_models


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--sample", default="test/2S1/HB15206.png")
    args = p.parse_args()
    root = ROOT / args.trace
    tag = "sde_test_40_10"
    folder = root / "spatial"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    torch.set_num_threads(3)
    data = make_dataset(meta["config"], "test")
    trial = {r["output"]: i for i, r in enumerate(data.records)}
    with (folder / f"{tag}_aspect_restore.csv").open(encoding="utf8") as f:
        record = next(r for r in csv.DictReader(f) if r["sample"] == args.sample)
    for start in range(0, 100, 10):
        sample, clean, _ = saved(root, tag, start, "clean")
        if args.sample in sample:
            ix = sample.index(args.sample)
            other, o, restored = saved(root, tag, start, "pgd")
            assert sample == other
            clean, o, restored = [x[ix : ix + 1] for x in (clean, o, restored)]
            break
    else:
        raise ValueError(f"Saved SDE chip absent: {args.sample}")
    neighbor = data[trial[record["near"]]][0][None]
    distant = data[trial[record["far"]]][0][None]
    estimator = load_models(root, torch.device("cpu"), include_mixed=True)[
        "anchor_mean"
    ]
    corrected = (restored - 2 * estimator(o)).clamp(0, 1)
    profile = (corrected + profile_update(o, corrected)).clamp(0, 1)
    images = [clean, neighbor, distant, o, corrected, profile]
    captions = [
        "原始干净图",
        f"同车近方位 {float(record['relative_near_deg']):.1f}°",
        f"同车远方位 {float(record['relative_far_deg']):.1f}°",
        "受扰输入",
        "偏差校正后",
        "亮暗分布校正后",
    ]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 6, figsize=(14, 6.8), layout="constrained")
    heat = []
    for j, (image, title) in enumerate(zip(images, captions)):
        contrast = (box(image, 5) - box(image, 17))[:, :, 16:112, 16:112]
        axes[0, j].imshow(image.squeeze().numpy(), cmap="gray", vmin=0, vmax=0.85)
        axes[0, j].set_title(title, fontsize=10)
        for i, (sign, cmap) in enumerate([(1, "Oranges"), (-1, "Blues")], 1):
            d = F.avg_pool2d((sign * contrast).clamp_min(0), 8).squeeze() * 255
            heat.append(
                axes[i, j].imshow(
                    d.numpy(), cmap=cmap, vmin=0, vmax=24, interpolation="nearest"
                )
            )
        for i in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    for i, text in enumerate(["显示幅度", "局部亮响应", "局部暗响应"]):
        axes[i, 0].set_ylabel(text)
    fig.colorbar(heat[-2], ax=axes[1, :], shrink=0.6, label="相对亮度（灰度级）")
    fig.colorbar(heat[-1], ax=axes[2, :], shrink=0.6, label="相对暗度（灰度级）")
    fig.savefig(folder / "aspect_profile_example.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
