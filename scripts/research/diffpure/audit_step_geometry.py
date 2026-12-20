"""Audit per-chip classification and structure on the held-out DDIM trial."""

import argparse
import csv
import json

import numpy as np

from advpur.common.config import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--tag", default="step_geometry_test_154_12")
    args = p.parse_args()
    trial = ROOT / args.trace / "spatial" / args.tag
    protocol = json.loads((trial / "protocol.json").read_text(encoding="utf8"))
    with (trial / "pred.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    ids = protocol["test_ids"]
    assert len(ids) == len(set(ids)) == protocol["n"]
    methods = ["raw", "base", "post", "lowband", "geometry"]
    groups = ["clean", "pgd", "autoattack"]
    assert len(rows) == len(ids) * len(methods) * len(groups)
    truth = np.array([s.split("/")[1] for s in ids])
    classes = np.unique(truth)
    rng = np.random.default_rng(20261221)
    pools = [np.flatnonzero(truth == name) for name in classes]
    sampled = np.concatenate(
        [rng.choice(pool, size=(20000, len(pool)), replace=True) for pool in pools],
        axis=1,
    )
    frame = {}
    for group in groups:
        r0 = {}
        for step in methods:
            selected = [r for r in rows if r["source"] == group and r["method"] == step]
            assert [r["sample"] for r in selected] == ids
            r0[step] = {
                "correct": np.array(
                    [r["label"] == r["pred"] for r in selected], dtype=int
                )
            }
            for feature in ("own_bright", "own_dark", "edit_rms"):
                vals = np.array([float(r[feature]) for r in selected])
                assert np.isfinite(vals).all()
                r0[step][feature] = vals
        frame[group] = r0
    frame["all"] = {
        step: {
            "correct": np.stack([frame[g][step]["correct"] for g in groups])
            .all(0)
            .astype(int)
        }
        for step in methods
    }

    def change(values, baseline):
        pair = values - baseline
        interval = np.quantile(pair[sampled].mean(1), [0.025, 0.975]).tolist()
        return dict(
            diff=float(pair.mean()),
            ci95=interval,
            higher=int((pair > 0).sum()),
            lower=int((pair < 0).sum()),
        )

    result = {}
    for group, r0 in frame.items():
        result[group] = {}
        for step, x in r0.items():
            row = {"correct": int(x["correct"].sum()), "n": len(ids)}
            row.update({k: float(v.mean()) for k, v in x.items() if k != "correct"})
            row["delta_base"] = {k: change(v, r0["base"][k]) for k, v in x.items()}
            if step == "geometry":
                row["delta_lowband"] = {
                    k: change(v, r0["lowband"][k]) for k, v in x.items()
                }
            result[group][step] = row
    (trial / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    for group, r0 in result.items():
        print(
            group,
            [
                [
                    k,
                    v["correct"],
                    round(v.get("own_dark", 0), 4),
                    round(v.get("edit_rms", 0), 3),
                ]
                for k, v in r0.items()
            ],
        )


if __name__ == "__main__":
    main()
