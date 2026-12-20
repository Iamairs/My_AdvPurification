"""Audit the held-out SDE trial and compare DDIM on identical chips."""

import argparse
import csv
import json

import numpy as np

from advpur.common.config import ROOT


def read(path):
    with path.open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def stats(method, baseline, draws):
    diff = method.astype(int) - baseline.astype(int)
    low, high = np.quantile(diff[draws].mean(1), [0.025, 0.975])
    return dict(
        correct=int(method.sum()),
        rescue=int((diff == 1).sum()),
        broken=int((diff == -1).sum()),
        change_pp=float(100 * diff.mean()),
        ci95_pp=[float(100 * low), float(100 * high)],
    )


def pack(rows, method, inputs, ids):
    vectors = []
    for input_name in inputs:
        group = [row for row in rows if row["source"] == input_name]
        assert [row["sample"] for row in group] == ids
        vectors.append([row[method] == row["label"] for row in group])
    return np.array(vectors)


def summarize_aspect(rows, ids, sources):
    summary = {}
    for source in sources:
        summary[source] = {}
        for feature in ("bright", "dark", "pixels"):
            selected = [
                r for r in rows if r["source"] == source and r["feature"] == feature
            ]
            variants = {}
            for name in ("raw", "sde", "corrected", "profile", "shifted", "detail"):
                group = [r for r in selected if r["method"] == name]
                assert group and len({r["sample"] for r in group}) == len(group)
                assert set(r["sample"] for r in group) <= set(ids)
                variants[name] = dict(
                    n=len(group),
                    correct=sum(r["pred"] == r["label"] for r in group),
                    **{
                        k: float(np.mean([float(r[k]) for r in group]))
                        for k in ("own_sim", "near_sim", "far_sim")
                    },
                )
            summary[source][feature] = variants
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    root = ROOT / args.trace
    folder = root / "spatial"
    cfg_sde = json.loads(
        (folder / "mixed_sde_test_130_12/protocol.json").read_text(encoding="utf8")
    )
    cfg_ddim = json.loads(
        (folder / "ddim_compute_130_12/protocol.json").read_text(encoding="utf8")
    )
    sde = read(folder / "mixed_sde_test_130_12/pred.csv")
    ddim = read(folder / "ddim_compute_130_12/pred.csv")
    ids = cfg_ddim["image_ids"]
    n = len(ids)
    assert cfg_sde["n"] == n == 120 and len(set(ids)) == n
    assert cfg_ddim["seed"] == cfg_sde["seed"]
    assert cfg_ddim["checkpoint"] == cfg_sde["checkpoint"]
    assert cfg_ddim["classifier"] == cfg_sde["classifier"]
    assert cfg_ddim["anchor"] == cfg_sde["field_models"]["anchor_mean"]
    assert cfg_ddim["cache"] == cfg_sde["cache"]
    prior = set(
        json.loads((root / "metadata.json").read_text(encoding="utf8"))["samples"]
    )
    for tag in (
        "test_0_40",
        "sde_test_40_10",
        "teacher_test_50_40",
        "mixed_test_90_40",
    ):
        prior.update(r["sample"] for r in read(folder / tag / "pred.csv"))
    assert not prior.intersection(ids)
    assert len(sde) == n * 3 and len(ddim) == n * 3 * len(cfg_ddim["schedule"])
    labels = np.array([sid.split("/")[1] for sid in ids])
    rng = np.random.default_rng(20261220)
    class_indices = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    assert len(class_indices) == 10 and all(len(idx) == 12 for idx in class_indices)
    draws = np.concatenate(
        [
            rng.choice(idx, size=(20000, len(idx)), replace=True)
            for idx in class_indices
        ],
        axis=1,
    )
    sources = ("clean", "pgd", "autoattack")

    def row_stats(group, primary, methods):
        def vector(method):
            arr = pack(group, method, sources, ids)
            return np.concatenate([arr, arr.all(axis=0, keepdims=True)])

        base = vector(primary)
        return {
            name: {
                tag: stats(row, b, draws)
                for tag, row, b in zip((*sources, "all"), vector(name), base)
            }
            for name in methods
        }

    summary = {
        "n": n,
        "sde": row_stats(
            sde,
            "clipped",
            [
                "base",
                "clipped",
                "anchor_mean_2",
                "mixed_mean_2",
                "mean_2",
                "paired_mean_2",
                "bandpass",
            ],
        ),
    }
    summary["ddim"] = {}
    for level, steps in cfg_ddim["schedule"]:
        rowset = [
            r for r in ddim if int(r["level"]) == level and int(r["nfe"]) == steps
        ]
        summary["ddim"][f"{level}_{steps}"] = row_stats(
            rowset, "base", ["base", "anchor", "bandpass"]
        )
    aspect_path = folder / "mixed_sde_test_130_12_aspect_restore.csv"
    if aspect_path.is_file():
        summary["aspect"] = summarize_aspect(read(aspect_path), ids, sources)
    (folder / "heldout_compute.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    for key, group in [("sde", summary["sde"]), *summary["ddim"].items()]:
        for k, val in group.items():
            print(key, k, [v["correct"] for v in val.values()])


if __name__ == "__main__":
    main()
