"""Paired contrasts for the trajectory probe. Resample images, not pixels or seeds."""

import argparse
from collections import defaultdict
import csv
import json
import numpy as np

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT


METRICS = (
    "error",
    "raw_error",
    "magnitude",
    "target_rms",
    "cleaned_error",
    "cosine",
    "same_sign",
    "hit",
    "strong_clean_edit",
    "correct",
)
CONTRASTS = ("CB", "ED", "BA", "DB", "CA")


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    proto = json.loads((out / "protocol.json").read_text(encoding="utf8"))
    groups = defaultdict(dict)
    with (out / "scores.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = row["split"], row["source"], row["probe"]
            index = int(row["seed"]), row["sample"]
            assert index not in groups[key]
            groups[key][index] = (int(row["label"]), [float(row[k]) for k in METRICS])
    summary = []
    comparisons = []
    for split, source in (
        ("val", "clean"),
        ("val", "pgd10"),
        ("test", "clean"),
        ("test", "pgd"),
        ("test", "autoattack"),
    ):
        if split not in proto:
            continue
        ids = proto[split]["ids"]
        n = len(ids)
        seeds = (61, 62, 63)
        cohort = {}
        for name in ("none", "A", "B", "C", "D", "E"):
            rows = groups[split, source, name]
            assert len(rows) == n * len(seeds)
            labels = np.array([rows[seeds[0], k][0] for k in ids])
            assert all([rows[t, k][0] for k in ids] == labels.tolist() for t in seeds)
            ref = np.array(
                [groups[split, "clean", "none"][seeds[0], k][0] for k in ids]
            )
            assert np.array_equal(labels, ref)
            cohort[name] = arr = np.array([[rows[t, k][1] for k in ids] for t in seeds])
            assert np.isfinite(arr).all()
            assert np.allclose(arr[:, :, 3], cohort["none"][:, :, 0])
            if name == "none":
                assert np.allclose(arr[0], arr[1]) and np.allclose(arr[0], arr[2])
            for tag, mean in zip([*seeds, "mean"], [*arr.mean(1), arr.mean((0, 1))]):
                summary.append(
                    dict(
                        split=split,
                        source=source,
                        probe=name,
                        seed=tag,
                        n=n,
                        **dict(zip(METRICS, mean)),
                    )
                )
            print(split, source, name, np.round(arr.mean((0, 1)), 5))
        # Same per-class draws across variants. All three fits stay together for each image.
        rng = np.random.default_rng(1729)
        ix = np.concatenate(
            [
                rng.choice(m, size=(5000, len(m)))
                for c in np.unique(labels)
                for m in [np.flatnonzero(labels == c)]
            ],
            axis=1,
        )
        for a, b in CONTRASTS:
            change = cohort[a] - cohort[b]
            avg = change.mean(0)
            for m, metric in enumerate(METRICS):
                values = avg[:, m]
                lo, hi = np.percentile(values[ix].mean(axis=1), [2.5, 97.5])
                comparisons.append(
                    dict(
                        split=split,
                        source=source,
                        contrast=f"{a}-{b}",
                        metric=metric,
                        diff=values.mean(),
                        lo=lo,
                        hi=hi,
                        positive=int((values > 0).sum()),
                        negative=int((values < 0).sum()),
                        n=n,
                        **{
                            f"seed{s}": change[i, :, m].mean()
                            for i, s in enumerate(seeds)
                        },
                    )
                )
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", comparisons)
    metadata = dict(
        protocol=file_hash(out / "protocol.json"),
        scores=file_hash(out / "scores.csv"),
        weights=[file_hash(out / f"probe_{s}.pt") for s in seeds],
        masks="A=input B=+end C=B+frames D=B+noise E=D+frames",
        steps=500,
        seeds=seeds,
        bootstrap_seed=1729,
        bootstrap_samples=5000,
    )
    (out / "analysis.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    summarize(ROOT / args.trace / "spatial/trajectory_information")
