"""Collapse repeated measurements by original image before drawing paired intervals."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from fit_noise_gap import protocol
from summarize_trajectory_information import write


def summarize(out):
    store = defaultdict(dict)
    proto, _ = protocol(out.parent / "noise_gap")
    for fn in ("scores.csv", "controls.csv"):
        with (out / fn).open(encoding="utf8") as h:
            reader = csv.DictReader(h)
            cols = reader.fieldnames[8:]
            for r in reader:
                group = store[r["split"], r["source"], r["method"]]
                k = (int(r["seed"]), int(r["path"]), r["sample"])
                assert k not in group
                group[k] = [int(r["label"]), *[float(r[c]) for c in cols]]
    summary = []
    per_image = []
    means = {}
    for (split, source, key), records in store.items():
        ids = proto[split]["ids"]
        n = len(ids)
        assert len(records) == 6 * n
        array = np.array(
            [[[records[s, p, i] for i in ids] for p in (0, 1)] for s in (61, 62, 63)]
        )
        assert np.isfinite(array).all()
        labels = array[0, 0, :, 0].astype(int)
        assert np.all(labels == array[:, :, :, 0])
        # Ratios and directions are undefined if a pair has zero signal.
        arr = array[:, :, :, 1:]
        valid = arr[0, 0, :, cols.index("target")] > 1e-6
        assert np.array_equal(
            arr[:, :, :, cols.index("target")] > 1e-6,
            np.broadcast_to(valid, arr.shape[:3]),
        )
        if source == "clean":
            assert not valid.any()
        paired = [
            "direction",
            "raw_cos",
            "hit",
            "raw_hit",
            "val_hit",
            "sign",
            "remaining",
            "paired_rank",
        ]
        mean = arr.mean((0, 1))
        means[split, source, key] = mean, labels, valid
        for title, a in [
            ("all", mean),
            ("original", arr[:, 0].mean(0)),
            ("repeat", arr[:, 1].mean(0)),
            *[(str(61 + i), v.mean(0)) for i, v in enumerate(arr)],
        ]:
            row = dict(
                split=split,
                source=source,
                method=key,
                run=title,
                n=n,
                nonzero=int(valid.sum()),
            )
            for j, c in enumerate(cols):
                values = a[valid, j] if c in paired else a[:, j]
                row[c] = values.mean() if len(values) else ""
            summary.append(row)
        for i, sample in enumerate(ids):
            row = dict(
                split=split, source=source, method=key, sample=sample, label=labels[i]
            )
            row.update(
                {
                    c: round(mean[i, j], 7) if valid[i] or c not in paired else ""
                    for j, c in enumerate(cols)
                }
            )
            per_image.append(row)
        if not key.startswith("shrink_"):
            print(
                split,
                source,
                key,
                n,
                int(valid.sum()),
                np.round(mean[:, [0, 3, 5, 6, 7, 8, 12]].mean(0), 4),
            )
    write(out / "summary.csv", summary)
    write(out / "per_image.csv", per_image)
    rows = []
    for split, source in sorted({k[:2] for k in means}):
        for a, b in (
            ("structure_clean", "unchanged"),
            ("structure_clean", "shrink_structure_clean"),
            ("structure_q", "level_q"),
            ("structure_q", "shrink_structure_q"),
            ("level_q", "q_only"),
            ("swap_structure_q", "structure_q"),
            ("mix_structure_q", "structure_q"),
            ("swap_structure_q", "unchanged"),
            ("mix_structure_q", "unchanged"),
            ("swap_structure_q", "swap_level_q"),
            ("mix_structure_q", "mix_level_q"),
        ):
            x, labels, valid = means[split, source, a]
            y, other, valid2 = means[split, source, b]
            assert np.array_equal(labels, other) and np.array_equal(valid, valid2)
            d = x - y
            rng = np.random.default_rng(134)
            ix = np.concatenate(
                [
                    rng.choice(z, size=(5000, len(z)))
                    for c in np.unique(labels)
                    for z in [np.where(labels == c)[0]]
                ],
                1,
            )
            for j, c in enumerate(cols):
                include = valid if c in paired else np.ones(len(labels), dtype=bool)
                if not include.any():
                    continue
                means_b = (d[ix, j] * include[ix]).sum(1) / include[ix].sum(1)
                lo, hi = np.percentile(means_b, [2.5, 97.5])
                rows.append(
                    dict(
                        split=split,
                        source=source,
                        contrast=a + " vs " + b,
                        metric=c,
                        n=int(include.sum()),
                        mean=d[include, j].mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    write(out / "contrasts.csv", rows)
    files = ["scores.csv", "controls.csv", *[f"swap_{s}.pt" for s in (61, 62, 63)]]
    (out / "audit.json").write_text(
        json.dumps({f: file_hash(out / f) for f in files}, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    summarize(ROOT / args.trace / "spatial/structure_gap")
