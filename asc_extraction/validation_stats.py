"""Report paired differences and stratified bootstrap intervals for validation."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .__main__ import project_path, write_json


COMPARISONS = (
    ("synthetic", "all", "fista_relax", 5, "point_relax", 5, ("hit_1px", "weak_hit_1px", "joint_pair_hit")),
    ("synthetic", "near_1px", "joint_relax", 5, "point_relax", 5, ("joint_pair_hit", "hit_1px")),
    ("mstar", "test", "fista_relax", 12, "point_relax", 12, ("repeatable_1px", "holdout_nmse")),
    ("mstar", "test", "joint_relax", 12, "point_relax", 12, ("repeatable_1px", "holdout_nmse")),
    ("mstar", "test", "line_relax", 12, "point_relax", 12, ("center_roi_nmse", "repeatable_1px")),
    ("mstar", "test", "point_relax", 24, "point_relax", 12,
     ("center_roi_nmse", "bright_peak_coverage", "repeatable_1px")),
    ("mstar", "test", "point_relax", 40, "point_relax", 24,
     ("center_roi_nmse", "bright_peak_coverage", "repeatable_1px")),
)


def group_key(row: dict) -> str:
    return row["scenario"] if row["kind"] == "synthetic" else Path(row["sample"]).parent.name


def paired_interval(rows: list[dict], kind: str, scenario: str, method: str, budget: int,
                    baseline: str, baseline_budget: int, metric: str, rng: np.random.Generator) -> dict:
    keys = (method, str(budget)), (baseline, str(baseline_budget))
    pairs = [dict(), dict()]
    for row in rows:
        if row["kind"] != kind or (scenario != "all" and row["scenario"] != scenario):
            continue
        setting = row["method"], row["budget"]
        if setting in keys and row.get(metric):
            pairs[keys.index(setting)][(group_key(row), row["sample"])] = float(row[metric])
    by_group = defaultdict(list)
    for key in sorted(pairs[0].keys() & pairs[1].keys()):
        by_group[key[0]].append(pairs[0][key] - pairs[1][key])
    if not by_group:
        raise ValueError(f"No paired observations for {kind}, {scenario}, {method}, {baseline}, {metric}")
    count = sum(map(len, by_group.values()))
    distribution = np.zeros(5_000)
    for group in by_group.values():
        values = np.asarray(group)
        indices = rng.integers(len(values), size=(len(distribution), len(values)))
        distribution += values[indices].sum(axis=1) / count
    lower, upper = np.quantile(distribution, [.025, .975])
    return {"kind": kind, "scenario": scenario, "method": method, "budget": budget,
            "baseline": baseline, "baseline_budget": baseline_budget, "metric": metric, "n_pairs": count,
            "difference": sum(map(sum, by_group.values())) / count, "bootstrap95": [float(lower), float(upper)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    root = project_path(args.run_directory)
    with (root / "samples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rng = np.random.default_rng(280447)
    results = [paired_interval(rows, *comparison[:-1], metric, rng)
               for comparison in COMPARISONS for metric in comparison[-1]]
    write_json(root / "paired_differences.json", {"interval": "stratified paired bootstrap, 5000 resamples",
                                                  "comparisons": results})


if __name__ == "__main__":
    main()
