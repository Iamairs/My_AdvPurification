"""以已有同场末图分解两种 PGD 来源的误差，不重新调用网络。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from scripts.research.local_reliability import coupling_report as analysis, report, strength, wide


def analyze(tab):
    """分别保留相对于原片的正交分解，以及处理干净图时也会引入的误差。"""
    clean = tab.load("raw", "clean")["output"]
    rows = []
    groups = [*tab.groups[1:], "vit_pgd"]

    def load(name, key):
        if key == "vit_pgd":
            return strength.record(tab, name, key)
        if name == "wide120":
            return wide.load(tab, key)
        return tab.load(name, key)

    for name in ("direct120", "positive", "wide120"):
        normal = load(name, "clean")["output"]
        series = []
        for key in groups:
            result = load(name, key)
            observed = load("raw", key)["output"]
            parts = analysis.mse_axes(result["output"], normal, clean, observed)
            np.testing.assert_allclose(parts["total"], result["scores"]["rmse"].double().numpy()**2,
                                       atol=1.e-4, rtol=1.e-6)
            if key == "vit_pgd":
                group = key
            else:
                group = report.group_name(key)
                series.append(parts)
            rows.append(analysis.record_row(name, group, parts))
        rows.append(analysis.record_row(name, "attack_mean", report.combine(series)))
    report.save(wide.DOC/"decomposition.csv", rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    analyze(report.Table("test"))
