"""Post-hoc sensitivity check: scale each method to the clean edit of its control."""

import csv
import argparse

import numpy as np

from advpur.common.config import ROOT
from summarize_trajectory_information import write


def compare(out):
    with (out / "scores.csv").open(encoding="utf8") as f:
        table = list(csv.DictReader(f))
    rows = []

    def values(split, source, name, seed):
        selection = [
            r
            for r in table
            if (r["split"], r["source"], r["probe"], r["seed"])
            == (split, source, name, str(seed))
        ]
        selection.sort(key=lambda r: r["sample"])
        return np.array(
            [
                [float(r[k]) for k in ("error", "magnitude", "target_rms", "label")]
                for r in selection
            ]
        ).T, [r["sample"] for r in selection]

    for a, b in [("C", "B"), ("E", "D"), ("C", "D")]:
        for calibrate in ("val", "test"):
            for source in ("clean", "pgd", "autoattack"):
                gains, errors, baseline = [], [], []
                for seed in (61, 62, 63):
                    clean, ids = values(calibrate, "clean", a, seed)
                    ref, other = values(calibrate, "clean", b, seed)
                    assert ids == other
                    g = ref[1].mean() / clean[1].mean()
                    gains.append(g)
                    (err, mag, target, labels), ids = values("test", source, a, seed)
                    control, other = values("test", source, b, seed)
                    assert ids == other and len(ids) == 200
                    # ||g*p-t||² = g||p-t||² + (1-g)||t||² + (g²-g)||p||²
                    sq = g * err**2 + (1 - g) * target**2 + (g**2 - g) * mag**2
                    assert sq.min() >= -1e-10
                    errors.append(np.sqrt(sq.clip(min=0)))
                    baseline.append(control[0])
                difference = np.array(errors) - np.array(baseline)
                rng = np.random.default_rng(1729)
                ix = np.concatenate(
                    [
                        rng.choice(np.where(labels == c)[0], (5000, 20))
                        for c in np.unique(labels)
                    ],
                    1,
                )
                low, high = np.percentile(difference.mean(0)[ix].mean(1), [2.5, 97.5])
                rows.append(
                    dict(
                        contrast=f"{a}-{b}",
                        calibrate=calibrate,
                        source=source,
                        mean_gain=np.mean(gains),
                        control=np.mean(baseline),
                        scaled=np.mean(errors),
                        delta=difference.mean(),
                        lo=low,
                        hi=high,
                        **{
                            f"seed{s}": difference[i].mean()
                            for i, s in enumerate((61, 62, 63))
                        },
                    )
                )
    write(out / "matched_edits.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    compare(ROOT / args.trace / "spatial/trajectory_information")
