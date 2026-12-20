"""Summarize paired accuracy, geometry, and bandwise direction with provenance checks."""

import argparse
import csv
import json

import numpy as np

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from audit_step_transport import mean, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace / "spatial"
    stem = f"{args.tag}_{'bias_bands' if args.raw else 'band_comparison'}"
    src = root / f"{stem}.csv"
    proto = json.loads(src.with_suffix(".protocol.json").read_text(encoding="utf8"))
    source = root / args.tag / "protocol.json"
    cfg = json.loads(source.read_text(encoding="utf8"))
    assert (
        proto["parent"] == file_hash(source)
        and proto["classifier"] == cfg["classifier"]
    )
    rows = read(src)
    inputs = ("clean", "pgd", "autoattack")
    groups = {key: [r for r in rows if r["source"] == key] for key in inputs}
    n = proto["n"]
    assert n == cfg["n"] and len(rows) == 3 * n
    ids = [r["sample"] for r in groups["clean"]]
    assert len(set(ids)) == n
    if "ids" in cfg:
        assert ids == cfg["ids"]
    for prev, digest in cfg.get("excluded_file_hashes", {}).items():
        earlier = root / prev / "pred.csv"
        assert digest == file_hash(earlier) and not set(ids).intersection(
            r["sample"] for r in read(earlier)
        )
    for prev, digest in cfg.get("excluded_protocol_hashes", {}).items():
        earlier = root / prev / "protocol.json"
        assert digest == file_hash(earlier)
        old = json.loads(earlier.read_text(encoding="utf8"))
        assert not set(ids).intersection(old.get("ids", old.get("test_ids", [])))
    labels = np.array([sid.split("/")[1] for sid in ids])
    groups_of_ids = [np.flatnonzero(labels == k) for k in sorted(set(labels))]
    rng = np.random.default_rng(20261226)
    draws = np.concatenate(
        [rng.choice(g, size=(10000, len(g)), replace=True) for g in groups_of_ids],
        axis=1,
    )
    report = {}
    correct = {}
    structure_controls = (
        ("protected_mid", "norm_mid"),
        ("learned_pixel_protected_mid", "learned_pixel_scaled_mid"),
    )
    for source, src_rows in groups.items():
        assert [r["sample"] for r in src_rows] == ids
        method_ok = {}
        report[source] = {}
        for m in proto["output_methods"]:
            pred = np.array([r[m] == r["label"] for r in src_rows], dtype=int)
            method_ok[m] = pred
        correct[source] = method_ok
        for m, pred in method_ok.items():
            delta = pred - method_ok["full"]
            report[source][m] = {
                "correct": int(pred.sum()),
                "rescued_vs_full": int((delta > 0).sum()),
                "broken_vs_full": int((delta < 0).sum()),
                "difference_vs_full_ci95_pp": (
                    100 * np.quantile(delta[draws].mean(1), [0.025, 0.975])
                ).tolist(),
                **{
                    k: mean(src_rows, m + "_" + k)
                    for k in (
                        "edit_rms",
                        "own_dark",
                        "own_bright",
                        "near_dark",
                        "near_bright",
                    )
                },
            }
        for band in ("dc", "long", "mid", "short"):
            report[source][band] = {
                key: float(np.median([float(r[key + "_" + band]) for r in src_rows]))
                for key in (
                    "edit_rms",
                    "residual_rms",
                    "response_cos",
                    "response_along",
                )
            }
        report[source]["matched_structure_controls"] = {}
        for protected, scaled in structure_controls:
            if protected not in method_ok or scaled not in method_ok:
                continue
            near_key = protected + "_near_dark"
            available = np.array([bool(row[near_key]) for row in src_rows])
            ci = []
            if available.any():
                dark_delta = np.array(
                    [
                        float(row[near_key]) - float(row[scaled + "_near_dark"])
                        if available[i]
                        else np.nan
                        for i, row in enumerate(src_rows)
                    ]
                )
                near_groups = [g[available[g]] for g in groups_of_ids]
                near_draws = np.concatenate(
                    [
                        rng.choice(g, size=(10000, len(g)), replace=True)
                        for g in near_groups
                        if len(g)
                    ],
                    axis=1,
                )
                ci = np.quantile(dark_delta[near_draws].mean(1), [0.025, 0.975]).tolist()
            delta = method_ok[protected] - method_ok[scaled]
            report[source]["matched_structure_controls"][protected] = dict(
                comparator=scaled,
                n_references=int(available.sum()),
                score_difference_near_dark_ci95=ci,
                correct_difference=int(delta.sum()),
                correct_difference_ci95_pp=(
                    100 * np.quantile(delta[draws].mean(1), [0.025, 0.975])
                ).tolist(),
            )
    report["all"] = {
        m: int(np.logical_and.reduce([correct[s][m] for s in inputs]).sum())
        for m in proto["output_methods"]
    }
    src.with_suffix(".summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    for source in inputs:
        print(
            source,
            [
                (
                    k,
                    report[source][k]["correct"],
                    report[source][k]["own_dark"],
                    report[source][k]["near_dark"],
                )
                for k in proto["output_methods"]
                if k
                in (
                    "base",
                    "full",
                    "only_long",
                    "zero_dc_short",
                    "protected_mid",
                    "norm_mid",
                    "learned_pixel_with_mid",
                    "learned_physical_with_mid",
                )
            ],
        )
    print("all", report["all"])


if __name__ == "__main__":
    main()
