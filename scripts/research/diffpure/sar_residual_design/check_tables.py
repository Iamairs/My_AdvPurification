"""Recheck archived denominators, matched counts and bootstrap intervals without a GPU or checkpoints."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs/research/diffpure/sar_residual_design"
sys.path.insert(0, str(ROOT / "src"))
from advpur.research.diffpure.sar_residual_design.statistics import intervals


def table(path):
    with (DOC / path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(float(x), float(y), rtol=1e-8, atol=1e-7)


def run(directory=DOC / "comparison"):
    meta = json.loads((DOC / "comparison/cohort.json").read_text(encoding="utf-8"))
    labels = np.asarray(meta["labels"])
    check(len(set(meta["ids"])) == 200 and sum(meta["previously_used"]) == 80, "IDs changed")
    check(np.all(np.bincount(labels) == 20), "Expect 20 per class")
    clean = table(directory / "clean.csv")
    for row in clean:
        check(int(row["correct"]) == int(row["original_correct"]) + int(row["rescued"]) - int(row["lost"]),
              "Clean transition sums differ")
    for budget in ("8", "4"):
        def within(file):
            return [r for r in table(directory / (file + ".csv")) if r["budget"] == budget]

        summary = {r["method"]: r for r in within("summary")}
        chips, groups = within("chips"), within("breakdown")
        check([r["id"] for r in chips] == meta["ids"], "Unpaired chip rows")
        check([int(r["label"]) for r in chips] == meta["labels"], "Changed label order")
        routes = [s for s in meta["routes"] if s.endswith(f"_{budget}_255")]
        check(len(routes) == 12, "Expected twelve conditions")
        check(len({int(r["eligible"]) for r in summary.values()}) == 1, "Inconsistent recovery denominators")
        for name, row in summary.items():
            per_id = np.array([int(v[name]) for v in chips])
            check(len(per_id) == 200 and np.all((per_id >= 0) & (per_id <= 12)), name)
            check(int(row["n"]) == 2400 and per_id.sum() == int(row["correct"]), name)
            close(row["accuracy"], per_id.mean() * 100 / 12)
            close(row["accuracy"], row["macro_accuracy"])
            check(int(row["correct"]) - int(summary["S"]["correct"]) == int(row["gain"]) - int(row["loss"]),
                  f"gain or loss mismatch: {name}")
            for scope in ("condition", "source", "class", "attack", "prior"):
                part = [r for r in groups if r["scope"] == scope and r["method"] == name]
                for field in ("n", "correct", "eligible", "recovered", "joint_rmse", "joint_four"):
                    check(sum(int(r[field]) for r in part) == int(row[field]), f"{scope}/{name}/{field}")
                for field in ("rmse", "ssim", "bright_iou", "edge_cos"):
                    close(sum(float(r[field]) * int(r["n"]) for r in part) / 2400, row[field])
        cond = {r["group"]: r for r in groups if r["scope"] == "condition" and r["method"] == "Q"}
        previous = None
        for flag in ("eligible", "recovered", "joint_rmse", "joint_four"):
            matrix = np.array([[int(c) for c in r[f"Q_{flag}_mask"]] for r in chips])
            check(matrix.shape == (200, 12) and np.isin(matrix, (0, 1)).all(), "Invalid mask")
            check(previous is None or np.all(matrix <= previous), "Nested recovery masks changed")
            np.testing.assert_array_equal(matrix.sum(0), [int(cond[r][flag]) for r in routes])
            np.testing.assert_array_equal(matrix.sum(1), [int(c["Q_" + flag]) for c in chips])
            previous = matrix
        diffs = np.array([int(r["Q"]) - int(r["S"]) for r in chips])[:, None] * (100 / 12)
        bounds = intervals(diffs, labels, meta["bootstrap_seed"], meta["bootstrap_draws"])
        close(diffs.mean(), summary["Q"]["delta_pp"])
        close(bounds[0, 0], summary["Q"]["low"])
        close(bounds[1, 0], summary["Q"]["high"])
        for method in ("Q", "S", "input"):
            for key in ("rmse", "ssim", "bright_iou", "edge_cos"):
                close(np.mean([float(r[f"{method}_{key}"]) for r in chips]), summary[method][key])
        for row in within("specificity"):
            close(float(row["source_change"]) - float(row["other_change"]), row["difference"])
        print(f"Verified {budget}/255: 200 originals, 12 conditions, {len(summary)} image methods")
    effects = DOC / "intervention/effects.csv"
    if effects.exists():
        for row in table(effects):
            close(float(row["amplitude_pp"]) + float(row["layout_pp"]), row["S_to_Q_pp"])
        print("Verified two-order intervention sums")


if __name__ == "__main__":
    run()
