"""Check the archived comparisons without models, external code, images, or a GPU."""
from __future__ import annotations

from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from advpur.research.mimicdiffusion import statistics as stats

DOC = ROOT / "docs/research/mimicdiffusion"
ROUTES = ("clean", "pgd_8_255", "fgsm_8_255", "autoattack_8_255")
SCOPES = dict(clean=[0], attacked=[1, 2, 3], **{k:[i] for i, k in enumerate(ROUTES) if i})


def verify(cond, msg):
    if not cond:
        raise ValueError(msg)


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-8, atol=1e-7)


def run(directory):
    def table(key):
        with (directory / (key + ".csv")).open(encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))

    def record(key):
        return json.loads((directory / (key + ".json")).read_text(encoding="utf-8"))

    cohort, parity, methods = record("cohort"), record("parity"), record("methods")
    ids, y = cohort["ids"], np.asarray(cohort["labels"])
    verify(len(set(ids)) == len(ids) == 200 and np.all(np.bincount(y) == 20), "Class balance changed")
    verify(parity["n"] == 16 and parity["states"] == 100 and parity["guided_steps"] == 69
           and parity["max_state_error"] == parity["max_image_error"] == 0
           and parity["reference_sha256"] == parity["raw_sha256"]
           and parity["prior"] == cohort["prior"] == methods["public"]["prior"], "Mismatch in public parity")
    settings = cohort["settings"]
    verify(settings["draws"] == 10000, "Changed bootstrap count")
    counts = stats.bootstrap(y, settings["bootstrap_seed"], settings["draws"])
    samples, summary = table("samples"), table("summary")
    n = len(methods)
    verify(len(samples) == 800*n and len(summary) == 5*n, "Incorrect denominators")
    verify(set(methods) == {row["method"] for row in samples}, "Incorrect method list")
    quality = ["rmse", "ssim", "clipped", "moved", "edge_cos", "paired_rmse", "same_prediction"]
    if directory.name == "mstar":
        quality.append("bright_iou")
    hit, groups = {}, {}
    for name in methods:
        rows = [r for r in samples if r["method"] == name]
        verify([r["id"] for r in rows] == ids*4, "Order or original IDs changed")
        verify([r["route"] for r in rows] == [k for k in ROUTES for _ in ids], "Bad source order")
        np.testing.assert_array_equal([int(r["label"]) for r in rows], np.tile(y, 4))
        scores = np.array([int(r["pred"]) for r in rows]).reshape(4, -1)
        verify(((0 <= scores) & (scores <= 9)).all(), "Invalid predicted class")
        if name == "input":
            for k, line in zip(ROUTES, scores, strict=True):
                meta = cohort["inputs"][k]
                np.testing.assert_array_equal(line, meta["predictions"])
                verify(meta["max_linf"] <= 8/255+2e-6, "Budget changed")
        hit[name] = scores == y
        groups[name] = {k: np.array([float(r[k]) for r in rows]).reshape(4,-1) for k in quality}
        np.testing.assert_array_equal(groups[name]["same_prediction"], scores == scores[:1])
    for row in summary:
        name, ix = row["method"], SCOPES[row["scope"]]
        good = hit[name][ix]
        success = ~hit["input"][ix] & hit["input"][:1]
        improves = groups[name]["rmse"][ix] < groups["input"]["rmse"][ix]
        verify(int(row["correct"]) == good.sum() and int(row["n"]) == good.size, name)
        close(row["accuracy"], 100*good.mean())
        for k, mask in (("eligible", success), ("recovered", good & success),
                        ("joint", good & success & improves), ("kept", good & hit["input"][:1]),
                        ("rescued", good & ~hit["input"][:1]), ("lost", ~good & hit["input"][:1]),
                        ("clean_to_wrong", ~good & hit[name][:1]), ("wrong_to_clean", good & ~hit[name][:1])):
            verify(int(row[k]) == int(mask.sum()), name + "/" + k)
        for k in quality:
            close(row[k], groups[name][k][ix].mean())
    for row in table("paired"):
        key, ref, ix = row["method"], row["reference"], SCOPES[row["scope"]]
        a, b = hit[key][ix], hit[ref][ix]
        verify(int(row["gain"]) == (a & ~b).sum() and int(row["loss"]) == (b & ~a).sum(), "Transitions")
        for metric in ("accuracy", "rmse", "ssim"):
            v = ((a.astype(float)-b)*100 if metric == "accuracy"
                 else groups[key][metric][ix]-groups[ref][metric][ix])
            keys = (["delta_pp", "low", "high"] if metric == "accuracy"
                    else [metric+"_"+k for k in ("mean","low","high")])
            lo, hi = np.percentile(counts @ v.mean(0)/len(y), [2.5,97.5])
            for val, k in zip((v.mean(), lo, hi), keys, strict=True):
                close(row[k], val)
    for row in table("decomposition"):
        name = row["method"]
        close(float(row["clean_mean"]) + float(row["extra_mean"]), row["attack_mean"])
        lead = 100*(hit[name].astype(float)-hit["diffpure"])
        diff = lead[1:].mean(0)-lead[0]
        close(row["extra_mean"], diff.mean())
        close(row["clean_mean"], lead[0].mean())
        close(row["attack_mean"], lead[1:].mean())
        lo, hi = np.quantile((counts @ diff)/len(y), [.025,.975])
        close(row["extra_low"], lo)
        close(row["extra_high"], hi)
    for row in table("classes"):
        ys = y == int(row["label"])
        matched = hit[row["method"]][SCOPES[row["scope"]]][:, ys]
        verify(matched.size == int(row["n"]) and matched.sum() == int(row["correct"]), "Class totals")
        close(100*matched.mean(), row["accuracy"])
    for row in table("trajectories"):
        spec = methods[row["method"]]["spec"]
        i = int(row["index"])
        if row["method"].startswith("heun_"):
            close(row["sigma_edm"], (80**(1/7) + i/99 * (.002**(1/7) - 80**(1/7)))**7)
            verify(not row["timestep"], "Native EDM has no VP index")
        else:
            verify(int(row["timestep"]) == 999-10*i, "Wrong time")
        verify(int(row["guided"]) == int(spec["first"] <= i <= spec["last"]), "Wrong guidance window")
        if not int(row["guided"]):
            close(row["step_rms"], 0)
        if row["scope"] == "clean":
            close(row["sign_difference"], 0)
    print(directory.name, len(ids), "unique test IDs,", n, "methods,", len(samples), "verified rows")


if __name__ == "__main__":
    for dataset in ("mstar", "cifar10"):
        run(DOC/dataset)
