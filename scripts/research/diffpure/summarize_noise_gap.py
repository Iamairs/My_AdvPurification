"""Group by source image first; pair methods on IDs; resample within classes."""

import argparse
import csv
from collections import defaultdict

import numpy as np

from advpur.common.config import ROOT
from fit_noise_gap import protocol
from probe_trajectory_information import SEEDS
from summarize_trajectory_information import write


def load(out, filename):
    with (out / filename).open(encoding="utf8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames[reader.fieldnames.index("method") + 1 :]
        cols = [k for k in cols if k not in ("sample", "label")]
        groups = defaultdict(dict)
        for row in reader:
            k = (row.get("split", "test"), row["source"], row["method"])
            sid = (int(row.get("seed", 0)), row["sample"])
            assert sid not in groups[k]
            groups[k][sid] = [int(row["label"]), *[float(row[name]) for name in cols]]
    return cols, groups


def summarize(out, filename, pairs):
    proto, _ = protocol(out)
    cols, groups = load(out, filename)
    samples = {}
    summary = []
    for (split, source, key), entries in groups.items():
        ids = proto[split]["ids"]
        seeds = (0,) if (0, ids[0]) in entries else SEEDS
        assert len(entries) == len(seeds) * len(ids)
        array = np.array([[entries[s, key_id] for key_id in ids] for s in seeds])
        assert np.isfinite(array).all()
        assert np.all(array[:, :, 0] == array[0, :, 0])
        labels = array[0, :, 0]
        metrics = array[:, :, 1:]
        samples[split, source, key] = labels, metrics
        for tag, mean in zip(
            [*seeds, "mean"], [*metrics.mean(1), metrics.mean((0, 1))]
        ):
            summary.append(
                dict(
                    split=split,
                    source=source,
                    method=key,
                    seed=tag,
                    n=len(ids),
                    **dict(zip(cols, mean)),
                )
            )
    comparisons = []
    for split, source in sorted({k[:2] for k in samples}):
        for a, b in pairs:
            labels, x = samples[split, source, a]
            other, y = samples[split, source, b]
            assert np.array_equal(labels, other)
            d = x - y
            rng = np.random.default_rng(1141)
            ix = np.concatenate(
                [
                    rng.choice(c, size=(5000, len(c)))
                    for label in np.unique(labels)
                    for c in [np.where(labels == label)[0]]
                ],
                1,
            )
            for i, metric in enumerate(cols):
                mean = d[:, :, i].mean(0)
                lo, hi = np.quantile(mean[ix].mean(1), [0.025, 0.975])
                comparisons.append(
                    dict(
                        split=split,
                        source=source,
                        contrast=f"{a}-{b}",
                        metric=metric,
                        delta=mean.mean(),
                        lo=lo,
                        hi=hi,
                        larger=(mean > 0).sum(),
                        n=len(mean),
                    )
                )
    stem = filename.split(".")[0]
    write(out / f"{stem}_summary.csv", summary)
    write(out / f"{stem}_contrasts.csv", comparisons)
    return samples, cols


def verify(out, samples, cols):
    proto, _ = protocol(out)
    count = 0
    with (out.parent / "trajectory_information/scores.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["probe"] not in ("A", "B", "D"):
                continue
            split = row["split"]
            i = proto[split]["ids"].index(row["sample"])
            s = SEEDS.index(int(row["seed"]))
            _, x = samples[split, row["source"], row["probe"]]
            for metric, old in (
                ("error", "error"),
                ("sign", "same_sign"),
                ("hit", "hit"),
                ("cosine", "cosine"),
            ):
                assert abs(x[s, i, cols.index(metric)] - float(row[old])) < 2e-5
            count += 1
    assert count == 7200
    print("replayed", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    out = ROOT / args.trace / "spatial/noise_gap"
    sample, cols = summarize(
        out,
        "scores.csv",
        [
            ("gap", "prediction"),
            ("gap", "A"),
            ("end_gap", "B"),
            ("noise_gap", "D"),
            ("D", "B"),
            ("wrong_noise", "B"),
            ("D", "wrong_noise"),
            ("noise_without_end", "A"),
            ("filtered_end", "B"),
            ("filtered_end", "D"),
            ("filtered_gap", "gap"),
            ("direct_filtered", "direct_edit"),
            ("direct_filtered_gap", "raw_gap"),
        ],
    )
    verify(out, sample, cols)
    summarize(
        out,
        "repeat.csv",
        [
            ("opposite", "single"),
            ("independent", "single"),
            ("opposite", "independent"),
        ],
    )
