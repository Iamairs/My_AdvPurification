"""Audit time placement, realized direct action, and held-out detail correction."""

import argparse
import csv
import json

import numpy as np

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def mean(rows, key):
    vals = [float(row[key]) for row in rows if row.get(key, "")]
    return float(np.mean(vals)) if vals else None


def index_rows(rows):
    result = {(r["source"], r["method"], r["sample"]): r for r in rows}
    assert len(result) == len(rows)
    return result


def summarize(rows, protocol):
    ids = protocol["test_ids"]
    assert len(ids) == len(set(ids)) == protocol["n"]
    sources = ("clean", "pgd", "autoattack")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    assert len(rows) == len(ids) * len(methods) * len(sources)
    result = {}
    correctness = {}
    rng = np.random.default_rng(20261222)
    labels = np.array([sid.split("/")[1] for sid in ids])
    indices = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    samples = np.concatenate(
        [rng.choice(ix, (20000, len(ix)), replace=True) for ix in indices], axis=1
    )
    lookup = index_rows(rows)
    for source in sources:
        result[source] = {}
        correctness[source] = {}
        ref = [lookup[source, "post", sid] for sid in ids]
        before = np.array([r["pred"] == r["label"] for r in ref], dtype=int)
        for method in methods:
            chosen = [lookup[source, method, sid] for sid in ids]
            pred = np.array([r["pred"] == r["label"] for r in chosen], dtype=int)
            delta = pred - before
            correctness[source][method] = pred.astype(bool)
            result[source][method] = dict(
                correct=int(pred.sum()),
                n=len(ids),
                rescued=int((delta > 0).sum()),
                broken=int((delta < 0).sum()),
                change_vs_post_ci95_pp=(
                    100 * np.quantile(delta[samples].mean(1), [0.025, 0.975])
                ).tolist(),
                **{
                    k: mean(chosen, k)
                    for k in [
                        "own_dark",
                        "own_bright",
                        "near_dark",
                        "near_bright",
                        "edit_rms",
                        "direct_action_rms",
                    ]
                },
            )
    result["all"] = {
        method: int(
            np.logical_and.reduce([correctness[s][method] for s in sources]).sum()
        )
        for method in methods
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    root = ROOT / a.trace / "spatial"
    folder = root / a.tag
    current = json.loads((folder / "protocol.json").read_text(encoding="utf8"))
    rows = read(folder / "pred.csv")
    summary = summarize(rows, current)
    if current.get("timing"):
        standard = root / "step_geometry_test_154_12"
        previous = json.loads((standard / "protocol.json").read_text(encoding="utf8"))
        base = index_rows(read(standard / "pred.csv"))
        assert current["test_ids"] == previous["test_ids"][: current["n"]]
        for key in (
            "seed",
            "sampling",
            "classifier",
            "pretrained",
            "head",
            "anchor",
            "cache",
        ):
            assert current[key] == previous[key]
        for row in rows:
            k = (row["source"], row["method"], row["sample"])
            if row["method"] in ("base", "raw", "post"):
                assert row["pred"] == base[k]["pred"]
                assert abs(float(row["own_dark"]) - float(base[k]["own_dark"])) < 1e-6
        if current.get("budget_source"):
            prior = root / "step_geometry_test_154_12_timing_transport/pred.csv"
            assert current["budget_source"] == file_hash(prior)
            pred = index_rows(read(prior))
            ratio = []
            for row in rows:
                if row["method"] == "observed_late":
                    actual = float(row["direct_action_rms"])
                    previous = float(
                        pred[row["source"], "early", row["sample"]]["direct_action_rms"]
                    )
                    assert actual <= previous + 3e-5
                    ratio.append(actual / previous)
            summary["action_match"] = dict(
                n=len(ratio), mean=float(np.mean(ratio)), minimum=float(np.min(ratio))
            )
    (folder / "duration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    for source in ("clean", "pgd", "autoattack"):
        print(
            source,
            [
                (
                    name,
                    r["correct"],
                    round(r["own_dark"], 4),
                    round(r["edit_rms"], 3),
                    r["direct_action_rms"],
                )
                for name, r in summary[source].items()
            ],
        )
    print("all", summary["all"], "match", summary.get("action_match"))


if __name__ == "__main__":
    main()
