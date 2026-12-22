"""Separate cross-view coupling, per-chip stability and classifier aggregation."""

import numpy as np
import pandas as pd
from adaptive_protocol import read
from adaptive_report import compare_pairs, validate
from adaptive_screen import setup
from adaptive_stats import bootstrap, paired
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.stability import (
    aligned,
    draws_by_image,
    repeated_comparison,
)


def summarize(df, meta, angles, out, comparisons):
    obs = aligned(df, meta)
    samples = pd.Index(meta["ids"], name="sample")
    by_id, shifts = [], []
    az = angles.loc[samples] if angles is not None else None
    for method, matrix in obs.items():
        scores = pd.DataFrame(draws_by_image(matrix), index=samples)
        delta = (scores.distinct - scores.shared).values[:, None] * 100
        low, high = bootstrap(
            delta,
            samples.str.split("/").str[1],
            np.floor(az.az / 30) if az is not None else None,
        )[0]
        shifts.append([method, delta.mean(), low, high])
        by_id.append(scores.assign(method=method, seed=-1).reset_index())
    outcomes = pd.concat(by_id, ignore_index=True).set_index(
        ["method", "seed", "sample"]
    )
    stats = outcomes.groupby("method").mean() * 100
    diffs = pd.DataFrame(
        shifts, columns=["method", "distinct_minus_shared_pp", "low", "high"]
    )
    stats.join(diffs.set_index("method")).to_csv(out / "stability.csv")
    tests = paired(outcomes, comparisons, angles)
    tests = tests.drop(columns=["seeds", "net_min", "net_max"]).rename(
        columns={
            "wins_total": "more_ids",
            "losses_total": "fewer_ids",
            "net_mean": "net_equivalent_ids",
        }
    )
    tests.to_csv(out / "paired.csv", index=False)
    flips, labels = [], []
    for k, ref in comparisons:
        counts = repeated_comparison(obs[k], obs[ref])
        views = [*meta["views"], "all"]
        if not (counts.sum(axis=(1, 2)) == len(samples)).all():
            raise ValueError("Lost observations")
        for view, hist in zip(views, counts, strict=True):
            for w in range(4):
                for l in range(4 - w):
                    flips.append([k, ref, view, w, l, hist[w, l]])
        for group in sorted(set(samples.str.split("/").str[1])):
            keep = samples.str.split("/").str[1] == group
            diff = obs[k][keep].min(2).astype(float) - obs[ref][keep].min(2)
            labels.append(
                [
                    k,
                    ref,
                    group,
                    len(diff),
                    100 * diff.mean(),
                    *(diff.sum(0).astype(int)),
                ]
            )
    pd.DataFrame(
        flips, columns=["method", "ref", "view", "wins", "losses", "n"]
    ).to_csv(out / "flips.csv", index=False)
    pd.DataFrame(
        labels, columns=["method", "ref", "class", "n", "delta_pp", *meta["seeds"]]
    ).to_csv(out / "classes.csv", index=False)
    print(stats.round(3).to_string())


def main():
    cfg = config()
    _, root = setup(cfg)
    source = root / "primary"
    meta = read(source / "protocol.json")
    hashes = (source / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
    files = [source / f"pred_{s}.csv" for s in meta["seeds"]]
    for f in [*files, source / "protocol.json"]:
        if f"{file_hash(f)}  {f.name}" not in hashes:
            raise ValueError("Changed predictions or protocol")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    validate(df, meta)
    out = source / "stability"
    out.mkdir(exist_ok=True)
    angles = pd.read_csv(root / "azimuths.csv", index_col="sample")
    summarize(df, meta, angles, out, compare_pairs(meta["methods"]))
    expected = pd.read_csv(source / "summary/single_accuracy.csv", index_col="method")
    obs = pd.read_csv(out / "stability.csv", index_col="method")
    np.testing.assert_allclose(expected["all"], obs.shared)
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in sorted(out.glob("*.csv"))),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
