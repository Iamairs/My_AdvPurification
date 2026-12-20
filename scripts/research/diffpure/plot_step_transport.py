"""Visualize DDIM direct gains and the measured state decomposition."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from advpur.common.config import ROOT
from advpur.research.diffpure.step_geometry import ddim_steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace / "spatial"
    proto = json.loads(
        (root / "step_geometry_test_154_12_timing_transport/protocol.json").read_text(
            encoding="utf8"
        )
    )
    with (root / "step_transport_trace.csv").open(encoding="utf8") as f:
        trace = [r for r in csv.DictReader(f) if r["source"] == "pgd"]
    times = ddim_steps(
        proto["sampling"]["noise_steps"], proto["sampling"]["sampling_steps"]
    )[::-1]
    gains = proto["transport_gain"][::-1]
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.2), layout="constrained")
    order = np.arange(1, 21)
    early, late = "#47759b", "#c45d36"
    axes[0].bar(order, gains, color=[early] * 10 + [late] * 10, width=0.75)
    axes[0].set(
        xlabel="反向采样步序（从高噪声到低噪声）",
        ylabel="本步修正的直接传递系数",
        title="前 10 步累计 0.688，后 10 步累计 3.389",
    )
    for ax, name, title in zip(
        axes[1:],
        ["early", "budgeted_late"],
        ["只在前半程修正", "后半程，直接改动预算 2 灰度级"],
    ):
        buckets = {
            i: [r for r in trace if int(r["time"]) == i and r["method"] == name]
            for i in times
        }
        for field, color, label, linestyle in [
            ("total_rms", "#263446", "状态总差异", "-"),
            ("accumulated_direct_rms", late, "直接改动留下的部分", "--"),
            ("accumulated_response_rms", early, "冻结主干重新估计造成的部分", ":"),
        ]:
            ax.plot(
                order,
                [np.mean([float(r[field]) for r in buckets[t]]) for t in times],
                color=color,
                label=label,
                lw=2,
                ls=linestyle,
            )
        ax.set(
            xlabel="反向采样步序",
            ylabel="相对原轨迹的 RMS（灰度级）",
            title=title,
            ylim=(0, 2.2),
        )
    for ax in axes:
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("直接传递较强的阶段与主干重新估计的影响")
    fig.savefig(root / "step_transport_trace.png", dpi=145)


if __name__ == "__main__":
    main()
