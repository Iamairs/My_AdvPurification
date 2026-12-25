"""Pair the two noise-training regimes with both observation levels and the same readers."""
import argparse
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from common import DOC, read, read_csv, write_rows
import capacity_report as report
from paired_readouts import draws

SEEDS = report.ct.SEEDS
CONDITIONS = (("fixed", 180), ("fixed", 100), ("varied", 180), ("varied", 100))
EFFECTS = {
    "varied_minus_fixed_at_180": (-1, 0, 1, 0),
    "varied_minus_fixed_at_100": (0, -1, 0, 1),
    "100_minus_180_in_fixed": (-1, 1, 0, 0),
    "100_minus_180_in_varied": (0, 0, -1, 1),
    "interaction": (1, -1, -1, 1),
}


def mlp_hits(labels):
    meta = read(DOC/"matched_readers_capacity.json")
    if meta["seeds"] != [2501, 2502, 2503] or meta["layers"] != "4":
        raise ValueError("Unexpected MLP readers")
    blocks = defaultdict(list)
    for r in read_csv(DOC/"matched_readers_capacity_items.csv"):
        blocks[r["route"], r["method"], int(r["model"])].append(r)
    result = {}
    for route in report.SPLITS["test"]:
        groups = []
        for mode, q in CONDITIONS:
            paired = []
            for seed in SEEDS:
                block = blocks.pop((route, f"large_{mode}_{q}_180", seed))
                if [(r["sample"], int(r["label"])) for r in block] != labels:
                    raise ValueError("Denoiser and reader trials are not aligned")
                correct = np.array([[r[f"mlp_{s}"] == r["label"] for r in block] for s in meta["seeds"]])
                paired.append(correct.mean(0))
            groups.append(paired)
        result[route] = np.asarray(groups)
    if blocks:
        raise ValueError("Found unexpected MLP predictions")
    return result


def compare(values, ix, reader, route):
    # Four conditions, three matched denoiser seeds, one mean accuracy per source image.
    if (values.shape != (4, len(SEEDS), ix.shape[1]) or not np.isfinite(values).all()
            or np.min(values) < 0 or np.max(values) > 1):
        raise ValueError("Unpaired predictions")
    for effect, coef in EFFECTS.items():
        # A four-term elementwise sum needs no BLAS dispatch or second OpenMP runtime.
        delta = 100*(np.asarray(coef, dtype=float)[:, None, None]*values).sum(axis=0)
        by_seed = delta.mean(1).tolist()
        low, high = np.quantile(delta.mean(0)[ix].mean(1), [.025, .975])
        yield dict(reader=reader, route=route, effect=effect, n=ix.shape[1], net_pp=round(mean(by_seed), 6),
                   sd=round(stdev(by_seed), 6), lo=round(float(low), 6), hi=round(float(high), 6),
                   **{f"diff_{s}": round(v, 6) for s, v in zip(SEEDS, by_seed)})


def alignment_effects():
    """Keep the readout fit fixed across the four paired denoising conditions."""
    import capacity_alignment as alignment

    table, labels = alignment.collect()
    ix = draws(labels, n=5000)
    rows = []
    for layers in report.evaluation.LAYERS:
        for route in alignment.ROUTES:
            for fit in ("dev_fit", "subset_mean", "centered", "affine"):
                hits = np.asarray([[run[fit] for run in table[mode, str(q), layers, route]]
                                   for mode, q in CONDITIONS])
                for row in compare(hits, ix, "krr_"+layers, route):
                    rows.append(dict(fit=fit, **row))
    write_rows(alignment.DEST/"effects.csv", rows)
    for r in rows:
        if r["fit"] == "dev_fit" and r["route"] == "pgd":
            print(r["reader"], r["effect"], r["net_pp"], r["lo"], r["hi"])


def main():
    _, hits, labels = report.evaluate(SEEDS)
    mlp = mlp_hits(labels["test"])
    ix = draws([label for _, label in labels["test"]], n=5000)
    rows = []
    for route in report.SPLITS["test"]:
        for layers in report.evaluation.LAYERS:
            krr = np.asarray([hits["test", route, layers, mode, q] for mode, q in CONDITIONS])
            rows.extend(compare(krr, ix, "krr_"+layers, route))
        rows.extend(compare(mlp[route], ix, "mlp_4", route))
    # Cross-check ordinary contrasts against the independently aggregated kernel report.
    old = {(r["route"], "krr_"+r["layers"], r["mode"], r["actual"], r["baseline"], r["base_actual"]): r
           for r in read_csv(DOC/"capacity_paired.csv") if r["split"] == "test"}
    for r in rows:
        if r["effect"] == "interaction" or r["reader"] == "mlp_4":
            continue
        ones = EFFECTS[r["effect"]]
        a, b = [CONDITIONS[ones.index(i)] for i in (1, -1)]
        expected = old.pop((r["route"], r["reader"], a[0], str(a[1]), b[0], str(b[1])))
        for field in ("net_pp", "sd", "lo", "hi"):
            if abs(r[field]-float(expected[field])) > 1e-5:
                raise ValueError(f"Different kernel effect {r}, {field}")
    if old:
        raise ValueError("Missing comparisons")
    write_rows(DOC/"capacity_effects.csv", rows)
    for r in rows:
        if r["route"] == "pgd":
            print(r["reader"], r["effect"], r["net_pp"], r["sd"], r["lo"], r["hi"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", action="store_true", help="Compare clean calibration strategies separately")
    if parser.parse_args().alignment:
        alignment_effects()
    else:
        main()
