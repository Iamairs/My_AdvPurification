"""Summarize multi-seed recognition and paired changes on the same test images."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .__main__ import project_path, write_json


def summarize(run: Path) -> dict:
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    classes = settings["classes"]
    index = {label: i for i, label in enumerate(classes)}
    seeds = settings["seeds"]
    prepared = json.loads((Path(settings["source"]) / "samples.json").read_text(encoding="utf-8"))
    serials = {row["source"]: row["serial"] for row in prepared["samples"] if "serial" in row}
    with (run / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_model = defaultdict(dict)
    labels = {}
    for row in rows:
        sample, label = row["sample"], row["label"]
        if labels.setdefault(sample, label) != label:
            raise ValueError(f"Sample {sample} has inconsistent labels")
        key = (int(row["seed"]), sample)
        predictions = by_model[row["variant"]]
        if key in predictions:
            raise ValueError(f"Duplicate prediction for {key}")
        predictions[key] = row["prediction"]
    samples = sorted(labels)
    target = np.array([index[labels[sample]] for sample in samples])
    result = {}
    rng = np.random.default_rng(764_101)
    groups = [np.flatnonzero(target == i) for i in range(len(classes))]
    # The same resampled images are used for both models, stratified by target class.
    boot = [g[rng.integers(len(g), size=(5_000, len(g)))] for g in groups]
    baseline = np.array([[index[by_model["image"][seed, sample]] for sample in samples] for seed in seeds])
    base_ok = baseline == target
    for variant, values in by_model.items():
        predictions = np.array([[index[values[seed, sample]] for sample in samples] for seed in seeds])
        ok = predictions == target
        scores = ok.mean(axis=1)
        delta = (ok.astype(float) - base_ok).mean(axis=0)
        interval = np.quantile(sum(delta[indices].sum(axis=1) for indices in boot) / len(samples), (.025, .975))
        matrices = []
        for row in predictions:
            matrix = np.zeros((len(classes), len(classes)), dtype=int)
            np.add.at(matrix, (target, row), 1)
            matrices.append(matrix.tolist())
        result[variant] = {"accuracy_per_seed": scores.tolist(), "mean_accuracy": float(scores.mean()),
                           "std_across_seeds": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                           "mean_macro_recall": float(np.mean([ok[:, g].mean() for g in groups])),
                           "mean_recall_by_class": {name: float(ok[:, g].mean()) for name, g in zip(classes, groups, strict=True)},
                           "mean_paired_gain_vs_image": float(delta.mean()), "paired_bootstrap95": interval.tolist(),
                           "corrections_per_seed": (ok & ~base_ok).sum(axis=1).tolist(),
                           "new_errors_per_seed": (~ok & base_ok).sum(axis=1).tolist(),
                           "confusion_per_seed": matrices}
        if serials:
            serial_groups = defaultdict(list)
            for i, sample in enumerate(samples):
                serial_groups[f"{labels[sample]}:{serials[sample]}"].append(i)
            result[variant]["serial_accuracy"] = {name: {"images": len(g), "accuracy": float(ok[:, g].mean())}
                                                  for name, g in sorted(serial_groups.items())}
        method_group = variant.split("_", 1)[0]
        peak_variant = f"{method_group}_png_peaks"
        if peak_variant in by_model and variant != peak_variant:
            peak_ok = np.array([[index[by_model[peak_variant][seed, sample]] for sample in samples]
                                for seed in seeds]) == target
            difference = (ok.astype(float) - peak_ok).mean(axis=0)
            result[variant]["mean_gain_vs_peaks"] = float(difference.mean())
            result[variant]["peak_paired_bootstrap95"] = np.quantile(
                sum(difference[indices].sum(axis=1) for indices in boot) / len(samples), (.025, .975)).tolist()
    return {"test_images": len(samples), "classes": classes, "seeds": seeds, "methods": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = project_path(args.run)
    write_json(run / "comparison.json", summarize(run))


if __name__ == "__main__":
    main()
