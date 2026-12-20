"""Audit matched structure-reference comparisons and paired classification."""

import argparse
import json

import numpy as np
from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from audit_step_transport import read, index_rows, mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument(
        "--suffix",
        choices=("view_reference", "trajectory_reference"),
        default="view_reference",
    )
    args = p.parse_args()
    folder = ROOT / args.trace / "spatial"
    name = f"{args.tag}_{args.suffix}"
    report = read(folder / f"{name}.csv")
    cfg = json.loads((folder / f"{name}.protocol.json").read_text(encoding="utf8"))
    ids = cfg["ids"]
    parent_file = folder / args.tag / "protocol.json"
    assert cfg["parent"] == file_hash(parent_file)
    parent = json.loads(parent_file.read_text(encoding="utf8"))
    if "excluded_file_hashes" in parent:
        assert ids == parent["ids"]
        for run, digest in parent["excluded_file_hashes"].items():
            filename = folder / run / "pred.csv"
            assert digest == file_hash(filename)
            assert not set(ids).intersection(r["sample"] for r in read(filename))
    assert len(ids) == cfg["n"] == len(set(ids))
    methods = list(dict.fromkeys(r["method"] for r in report))
    sources = ("clean", "pgd", "autoattack")
    assert len(report) == len(ids) * len(methods) * len(sources)
    by_key = index_rows(report)
    stats = {}
    masks = {}
    rng = np.random.default_rng(20261223)
    labels = np.array([sid.split("/")[1] for sid in ids])
    chunks = [np.flatnonzero(labels == y) for y in np.unique(labels)]
    samples = np.concatenate(
        [rng.choice(ch, (10000, len(ch)), replace=True) for ch in chunks], 1
    )
    for source in sources:
        stats[source] = {}
        masks[source] = {}
        bl = np.array(
            [
                by_key[source, "baseline", sid]["pred"]
                == by_key[source, "baseline", sid]["label"]
                for sid in ids
            ],
            dtype=int,
        )
        reference = np.array(
            [
                by_key[source, "observed", sid]["pred"]
                == by_key[source, "observed", sid]["label"]
                for sid in ids
            ],
            dtype=int,
        )
        for mode in methods:
            rows = [by_key[source, mode, sid] for sid in ids]
            ok = np.array([r["pred"] == r["label"] for r in rows], dtype=int)
            fields = {
                k: mean(rows, k)
                for k in (
                    "reference_error",
                    "trajectory_reference_error",
                    "own_dark",
                    "own_bright",
                    "near_dark",
                    "near_bright",
                    "edit_rms",
                    "margin",
                )
            }
            delta = ok - bl
            stats[source][mode] = dict(
                correct=int(ok.sum()),
                n=len(ids),
                rescued=int((delta > 0).sum()),
                broken=int((delta < 0).sum()),
                versus_baseline_pp=(
                    100 * np.quantile(delta[samples].mean(1), [0.025, 0.975])
                ).tolist(),
                versus_observed_pp=(
                    100 * np.quantile((ok - reference)[samples].mean(1), [0.025, 0.975])
                ).tolist(),
                **fields,
            )
            masks[source][mode] = ok.astype(bool)
    stats["all"] = {
        m: int(np.logical_and.reduce([masks[s][m] for s in sources]).sum())
        for m in methods
    }
    if args.tag == "mixed_sde_test_178_7":
        for run in (
            "test_0_40",
            "sde_test_40_10",
            "teacher_test_50_40",
            "mixed_test_90_40",
            "mixed_sde_test_130_12",
            "mixed_sde_test_142_12",
            "step_geometry_test_154_12",
            "step_geometry_test_166_12_detail",
        ):
            old = read(folder / run / "pred.csv")
            assert not set(ids).intersection(r["sample"] for r in old)
    (folder / f"{name}.summary.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )
    for source in sources:
        print(
            source,
            [
                (
                    k,
                    v["correct"],
                    round(v["reference_error"], 4),
                    round(v["own_dark"], 4),
                    round(v["margin"], 3),
                )
                for k, v in stats[source].items()
            ],
        )
    print("all", stats["all"])


if __name__ == "__main__":
    main()
