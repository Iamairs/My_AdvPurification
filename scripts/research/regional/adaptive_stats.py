"""Paired per-ID and azimuth-sector bootstrap with repeated draws kept together."""

import sys

import numpy as np
import pandas as pd

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT, resolve_path
from advpur.common.data import make_dataset

sys.path.insert(0, str(ROOT))
from asc_extraction.phoenix import read_phoenix


def azimuths(cfg, ids, split="test"):
    raw = resolve_path(cfg["regional_metrics"]["raw"])
    data = make_dataset(cfg, split)
    records = {r["output"]: r for r in data.records}
    rows = []
    for sid in ids:
        rec = records[sid]
        file = (raw / rec["source"]).resolve()
        if not file.is_relative_to(raw) or file_hash(file) != rec["source_sha256"]:
            raise ValueError("Raw file differs from the conversion manifest")
        header = read_phoenix(file).header
        rows.append(
            [sid, rec["class"], rec["target_serial"], float(header["TargetAz"]) % 360]
        )
    table = pd.DataFrame(rows, columns=["sample", "class", "serial", "az"]).set_index(
        "sample"
    )
    if not np.isfinite(table.az).all() or table.index.duplicated().any():
        raise ValueError("Invalid azimuth records")
    return table


def bootstrap(samples, groups, sectors=None, draws=5000, seed=623):
    """Retain each class' original weight, including unequal angular bin sizes."""
    samples = np.asarray(samples, dtype=np.float64)
    groups = np.asarray(groups)
    if (
        len(samples) != len(groups)
        or samples.ndim != 2
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected finite N x K paired differences")
    total = np.zeros((draws, samples.shape[1]), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for label in np.unique(groups):
        mask = groups == label
        values = samples[mask]
        if sectors is None:
            units = values
            sizes = np.ones(len(units))
        else:
            _, index, sizes = np.unique(
                np.asarray(sectors)[mask], return_inverse=True, return_counts=True
            )
            units = np.zeros((len(sizes), samples.shape[1]))
            np.add.at(units, index, values)
        n = len(units)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.float64)
        total += (counts @ units) * (len(values) / (counts @ sizes))[:, None]
    return np.percentile(total / len(samples), [2.5, 97.5], axis=0).T


def paired(wide, comparisons, angles=None):
    """wide is indexed by method, seed, sample. All columns are binary outcomes."""
    rows = []
    matrices = []
    anchor = None
    for a, b in comparisons:
        diff = wide.loc[a].sort_index() - wide.loc[b].sort_index()
        average = diff.groupby(level="sample").mean()
        if anchor is not None and not average.index.equals(anchor):
            raise ValueError("Different comparison populations")
        anchor = average.index
        matrices.append(average.to_numpy() * 100)
        for metric in diff.columns:
            col = diff[metric]
            seed_sums = col.groupby(level="seed").sum()
            rows.append(
                [
                    a,
                    b,
                    metric,
                    len(average),
                    len(seed_sums),
                    int((col > 0).sum()),
                    int((col < 0).sum()),
                    seed_sums.mean(),
                    seed_sums.min(),
                    seed_sums.max(),
                    100 * col.mean(),
                ]
            )
    tab = pd.DataFrame(
        rows,
        columns=[
            "method",
            "ref",
            "view",
            "n",
            "seeds",
            "wins_total",
            "losses_total",
            "net_mean",
            "net_min",
            "net_max",
            "delta_pp",
        ],
    )
    delta = np.hstack(matrices)
    classes = anchor.str.split("/").str[1]
    tab[["lo", "hi"]] = bootstrap(delta, classes)
    if angles is not None:
        observed = angles.loc[anchor]
        if not np.array_equal(classes, observed["class"]):
            raise ValueError("Invalid pairing of azimuths")
        for size in (15, 30):
            bins = np.floor(observed.az / size)
            tab[[f"lo_{size}", f"hi_{size}"]] = bootstrap(delta, classes, bins)
    return tab


def prior_audit(cfg):
    root = resolve_path(cfg["adaptive"]["output"])
    old = resolve_path(cfg["gain"]["output"])
    df = pd.read_csv(old / "test.csv")
    wide = df.pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )
    if wide.isna().any().any() or len(wide) != 2225 * 7:
        raise ValueError("Incomplete historical comparison")
    wide["all"] = wide.min(axis=1)
    angles = azimuths(cfg, sorted(df["sample"].unique()))
    angles.to_csv(root / "azimuths.csv")
    pairs = [
        ("attention", "uniform"),
        ("gated_attention", "uniform"),
        ("gated_attention", "attention"),
        ("gain", "uniform"),
        ("gain", "gain_shift"),
    ]
    result = paired(wide, pairs, angles)
    print(result[result.view.isin(["all", "clean"])].round(3).to_string(index=False))
    result.to_csv(root / "prior_intervals.csv", index=False)


if __name__ == "__main__":
    from train import config

    prior_audit(config())
