"""Descriptive paired SOC contrasts. No model is loaded and no test-time selection is done here."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/shared_restore/results"
METRICS = ("ssim", "rmse", "bright_iou", "edge_cos", "stable_rmse", "dark_rmse", "contrast_rmse",
           "low_rmse", "detail_rmse", "displacement")
PRIMARY = ("ssim", "rmse", "bright_iou", "stable_rmse", "dark_rmse", "contrast_rmse")
SEED = 20261226


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def paired_weights(labels, repetitions=5000, seed=SEED):
    """Reuse the same class-stratified sampling counts for every comparison on this set."""
    generator = np.random.default_rng(seed)
    y = np.asarray(labels)
    weights = np.zeros((repetitions, len(y)), dtype=np.float64)
    for k in np.unique(y):
        idx = np.flatnonzero(y == k)
        samples = generator.choice(idx, size=(repetitions, len(idx)))
        np.add.at(weights, (np.arange(repetitions)[:, None], samples), 1)
    if not np.all(weights.sum(1) == len(y)):
        raise ValueError("Incomplete bootstrap")
    return weights/len(y)


def effects(tags, arrays, weights):
    v = np.stack(arrays, axis=1)
    if len(tags) != v.shape[1] or v.shape[0] != weights.shape[1] or not np.isfinite(v).all():
        raise ValueError("Bad paired contrast")
    lo, hi = np.quantile(weights @ v, [.025, .975], axis=0)
    mean = v.mean(0)
    return [dict(**tag, delta=round(float(mean[k]), 7), lo=round(float(lo[k]), 7), hi=round(float(hi[k]), 7))
            for k, tag in enumerate(tags)]


def collect(path, readers, n=2425, metrics=METRICS):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            groups[r["route"], r["method"]].append(r)
    first, blocks = None, {}
    for pair, group in groups.items():
        labels = [(r["sample"], int(r["label"])) for r in group]
        if first is None:
            first = labels
        if first != labels or len({v for v, _ in labels}) != n or len(labels) != n:
            raise ValueError(f"Unpaired samples {pair}")
        block = {k: np.array([r[k] for r in group], dtype=np.float64) for k in (*readers, *metrics)}
        if not all(np.isfinite(v).all() for v in block.values()):
            raise ValueError("Invalid metric")
        if not all(np.isin(block[k], np.arange(10)).all() for k in readers):
            raise ValueError("Invalid class")
        blocks[pair] = block
    return first, blocks


def summarize(identities, blocks, readers, comparisons, metrics=METRICS, primary=PRIMARY):
    y = np.array([label for _, label in identities])
    n = len(y)
    weights = paired_weights(y)
    scores, fidelity, tags, diffs, deltas = [], [], [], [], []
    for (rt, method), vals in blocks.items():
        tag = dict(route=rt, method=method, n=n)
        fidelity.append(dict(**tag, **{k: round(float(vals[k].mean()), 7) for k in metrics}))
        for name in readers:
            correct = vals[name] == y
            scores.append(dict(**tag, reader=name, correct=int(correct.sum()), pct=round(100*float(correct.mean()), 6)))
    for rt in sorted({k[0] for k in blocks}):
        for method, ref in comparisons:
            a, b = [blocks[rt, m] for m in (method, ref)]
            tag = dict(route=rt, method=method, baseline=ref, n=n)
            for name in readers:
                d = (a[name] == y).astype(int)-(b[name] == y).astype(int)
                tags.append(dict(**tag, metric=name, better=int(sum(d == 1)), worse=int(sum(d == -1))))
                diffs.append(d*100.)
            for k in primary:
                d = a[k]-b[k]
                good = d if k in ("ssim", "bright_iou", "edge_cos") else -d
                tags.append(dict(**tag, metric=k, better=int(sum(good > 0)), worse=int(sum(good < 0))))
                diffs.append(d)
            if len(diffs) >= 96:
                deltas.extend(effects(tags, diffs, weights))
                tags, diffs = [], []
    if tags:
        deltas.extend(effects(tags, diffs, weights))
    return dict(scores=scores, fidelity=fidelity, paired=deltas)


def main():
    directory = DOC/"baseline"
    readers = ("res", "mob")
    comparisons = (("shared_ddim", "native_ddim"), ("shared_pair", "dual_pair"),
                   ("shared_single", "dual_single"), ("shared_pair", "native_pair"),
                   ("shared_pair", "shared_single"), ("shared_pair", "shared_ddim"),
                   ("shared_pair", "raw"), ("shrunk", "shared_pair"), ("shrunk", "raw"))
    identities, blocks = collect(directory/"items.csv", readers)
    if len(blocks) != 45:
        raise ValueError("Missing groups")
    summaries = summarize(identities, blocks, readers, comparisons)
    for name, result in summaries.items():
        write(directory/(name+".csv"), result)
    for r in summaries["scores"]:
        if r["route"] == "clean" or r["route"].startswith(r["reader"]):
            print(r["route"], r["reader"], r["method"], r["correct"], r["pct"])


if __name__ == "__main__":
    main()
