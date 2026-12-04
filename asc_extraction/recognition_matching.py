"""Compare one-to-one template matching on the same local V3 extraction caches."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .__main__ import project_path, write_json
from .recognition import METHODS


def prepare(centers: np.ndarray, count: int = 15) -> np.ndarray:
    chosen = centers[np.argsort(-centers[:, 2], kind="stable")[:count]].copy()
    chosen[:, :2] -= chosen[:5, :2].mean(axis=0)
    chosen[:, 2] /= max(float(chosen[:, 2].max()), 1e-12)
    return chosen


def distance(first: np.ndarray, second: np.ndarray, radius: float, amplitude_weight: float) -> float:
    pos = cdist(first[:, :2], second[:, :2]) / radius
    amp = cdist(first[:, 2:3], second[:, 2:3], metric="cityblock")
    # Clipping at the missing-pair cost lets the assignment ignore unrelated centers.
    costs = np.minimum(pos + amplitude_weight * amp, 1.)
    left, right = linear_sum_assignment(costs)
    return float(costs[left, right].mean())


def run_match(data: Path, out: Path):
    metadata = json.loads((data / "samples.json").read_text(encoding="utf-8"))
    records = metadata["samples"]
    classes = metadata["class_names"]
    train, val, test = [[i for i, row in enumerate(records) if row["split"] == split]
                        for split in ("train", "val", "test")]
    labels = np.array([classes.index(row["label"]) for row in records])
    features = {method: [] for method in METHODS}
    for sample in records:
        path = data / "centers" / sample["split"] / sample["label"] / (Path(sample["png"]).stem + ".npz")
        with np.load(path, allow_pickle=False) as values:
            for method in METHODS:
                features[method].append(prepare(values[method]))
    results, predictions = {}, []
    for name, chips in features.items():
        def predict(indices, radius, weight):
            match = np.array([[distance(chips[i], chips[j], radius, weight) for j in train] for i in indices])
            return labels[np.asarray(train)[match.argmin(axis=1)]]

        search = []
        for radius, weight in ((4., 0.), (7., 0.), (10., 0.), (4., .25), (7., .25), (10., .25)):
            acc = float(np.mean(predict(val, radius, weight) == labels[val]))
            search.append({"radius": radius, "amplitude_weight": weight, "validation_accuracy": acc})
        best = max(search, key=lambda row: row["validation_accuracy"])
        prediction = predict(test, best["radius"], best["amplitude_weight"])
        results[name] = {"selected": best, "validation_search": search,
                         "test_accuracy": float(np.mean(prediction == labels[test])),
                         "per_class": {label: float(np.mean(prediction[labels[test] == c] == c))
                                       for c, label in enumerate(classes)}}
        predictions.extend({"method": name, "sample": records[i]["png"], "label": classes[labels[i]],
                            "prediction": classes[j]} for i, j in zip(test, prediction, strict=True))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", {"data": str(data), "n_test": len(test), "methods": results})
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run_match(project_path(args.data), project_path(args.out))


if __name__ == "__main__":
    main()
