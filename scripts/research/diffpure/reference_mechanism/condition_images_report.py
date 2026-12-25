"""Paired image outputs for the same B3 and different first-step references."""
from collections import defaultdict

import numpy as np

from common import DOC, read_csv, write_rows
from transfer_report import interval
from condition_images import tf, NAMES


def main():
    grouped = defaultdict(list)
    for path in (tf.DEST/"base.csv", tf.DEST/"late.csv", DOC/"condition_images_items.csv"):
        for r in read_csv(path):
            grouped[r["route"], r["method"]].append(r)
    scores, direction = [], []
    for rt in tf.ROUTES:
        base = grouped[rt, "ddim"]
        ids = [r["sample"] for r in base]
        labels = np.array([int(r["label"]) for r in base])
        assert len(set(ids)) == 200 and np.all(np.bincount(labels) == 20)
        rng = np.random.default_rng(20261225)
        ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
        def field(name, k):
            g = grouped[rt, name]
            assert [r["sample"] for r in g] == ids
            assert np.array_equal([int(r["label"]) for r in g], labels)
            value = np.array([float(r[k]) for r in g])
            return (value == labels).astype(float)*100 if k in ("resnet", "mobile", "reference") else value
        for name in ("ddim", "late", "replayed_B3", *NAMES):
            metrics = {k: field(name, k) for k in ("resnet", "mobile", "reference", "cosine", "rmse", "ssim",
                                                    "edge_cos", "bright_iou", "reference_cos", "change")}
            scores.append(dict(route=rt, method=name, n=len(ids), **{k: round(float(v.mean()), 7)
                                                                     for k, v in metrics.items()}))
            if name in NAMES:
                for baseline in ("replayed_B3", "ddim", "own_ref"):
                    for k, v in metrics.items():
                        if baseline == "own_ref" and k != "resnet":
                            continue
                        ref = metrics["reference"] if baseline == "own_ref" else field(baseline, k)
                        diff, lo, hi = interval(v-ref, ix)
                        direction.append(dict(route=rt, method=name, baseline=baseline, metric=k, n=len(v),
                                              delta=diff, lo=lo, hi=hi, higher=int((v > ref).sum()),
                                              lower=int((v < ref).sum())))
            print(rt, name, [scores[-1][k] for k in ("reference", "resnet", "mobile")], flush=True)
    write_rows(DOC/"condition_images.csv", scores)
    write_rows(DOC/"condition_images_paired.csv", direction)


if __name__ == "__main__":
    main()
