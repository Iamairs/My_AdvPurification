"""Check the archived comparisons without models, external code, images, or a GPU."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import hashlib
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


def exact(rows, keys, expected):
    actual = [tuple(r[k] for k in keys) for r in rows]
    verify(len(actual) == len(set(actual)) and set(actual) == set(expected), "Missing or duplicated rows: " + str(keys))


def check_batch(record, cohort, parity, preds):
    verify(record["dataset"] == cohort["dataset"] and record["reader"] == cohort["sha256"]
           and record["prior"] == cohort["prior"] and record["source"] == parity["source"], "Wrong batch resources")
    y = np.asarray(cohort["labels"])
    rows = record["tests"]
    exact(rows, ("route", "start"), [(ROUTES[1],0)] + [(r,192) for r in ROUTES])
    for test in rows:
        start = test["start"]
        n = 16 if start == 0 else 8
        verify(test["n"] == test["reference_batch"] == n and test["seed"] == 1+start and
               test["max_error"] <= 2e-5 and len(test["upstream"]) == n, "Wrong batch replay")
        if test["max_error"] == 0:
            verify(test["source"] == test["replica"], "State digest mismatch")
        fixed = preds[ROUTES.index(test["route"])]
        np.testing.assert_array_equal(fixed[start:start+n], test["fixed"])
        actual = fixed.copy()
        actual[start:start+n] = test["upstream"]
        verify((actual != fixed).sum() == test["changed"] and (actual == y).sum() == test["correct_actual"]
               and (fixed == y).sum() == test["correct_fixed"], "Wrong batch counts")
        if start == 0:
            verify(test["changed"] == test["difference_rmse"] == 0, "First PGD-20 batch diverged")


def check_selection(data, stability, record, methods):
    """Recompute selection directly from all validation labels and predictions."""
    source = record["identity"]
    ids = source["ids"]
    verify(len(ids) == len(set(ids)) == 100 and all(k.startswith("val/") for k in ids)
           and set(ids).isdisjoint(data["ids"] + stability["ids"]), "Validation IDs overlap")
    verify(source["labels"] == list(range(10))*10 and source["prior"] == data["prior"]
           and source["reader"] == data["sha256"] and source["manifest"] == data["manifest"]
           and source["reference_batch"] == 16 and source["seed"] == 71035, "Wrong validation inputs")
    ratios = [2.**i for i in range(-3, 4)]
    verify(ratios == source["ratios"] == [row["multiplier"] for row in record["rows"]], "Missing validation value")
    for row in record["rows"]:
        scores = np.asarray(row["predictions"])
        errors = np.asarray(row["errors"])
        verify(scores.shape == errors.shape == (100,) and row["n"] == 100 and row["rho"] == 3000*row["multiplier"]
               and ((scores >= 0) & (scores <= 9)).all() and ((errors >= 0) & (errors <= 255)).all()
               and row["correct"] == int((scores == source["labels"]).sum()), "Wrong validation predictions")
        close(row["rmse"], errors.mean())
    choices = sorted(record["rows"], key=lambda v: (-v["correct"], v["rmse"], abs(np.log2(v["multiplier"]))))
    chosen = choices[0]["multiplier"] if choices[0]["correct"] > record["rows"][3]["correct"] else 1.
    verify(record["selected"] == chosen and ("calibrated" in methods) == (chosen != 1.), "Incorrect validation choice")
    if chosen != 1.:
        ident = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        verify(methods["calibrated"]["extra"]["selection"] == ident
               and methods["calibrated"]["spec"] == dict(methods["public"]["spec"], rho=3000*chosen),
               "Test did not use the validation choice")


def check_response(table, methods, ids, hit, groups, predictions, counts):
    """Verify selection, the orthogonal decomposition and the paired ratio intervals."""
    rows, results = table("response_samples"), table("response")
    arms = {"public", "calibrated"} & set(methods)
    exact(results, ("method",), ((m,) for m in arms))
    verify({r["method"] for r in rows} == arms, "Unexpected response arms")
    for totals in results:
        method = totals["method"]
        clean = hit["input"][0] & hit["diffpure"][0] & hit[method][0]
        eligible = clean & ~hit["input"][1:]
        i, j = np.nonzero(eligible)
        chosen = [r for r in rows if r["method"] == method]
        verify((int(totals["clean_ids"]), int(totals["used_ids"]), int(totals["views"])) ==
               (int(clean.sum()), len(set(j)), len(j)), "Wrong response denominator")
        verify([(r["route"], r["id"]) for r in chosen] == [(ROUTES[a+1], ids[b]) for a,b in zip(i,j,strict=True)],
               "Not matched on common clean predictions")
        observed = {}
        for tag, key in (("method", method), ("dp", "diffpure")):
            record = {k: np.array([float(r[tag+"_"+k]) for r in chosen])
                      for k in ("error","same_error","gain","response","orthogonal")}
            observed[tag] = record
            np.testing.assert_array_equal(record["error"], ~hit[key][i+1,j])
            np.testing.assert_array_equal(record["same_error"], predictions[key][i+1,j] == predictions["input"][i+1,j])
            np.testing.assert_allclose(record["response"], groups[key]["paired_rmse"][i+1,j], atol=2e-5, rtol=1e-6)
            comp = record["gain"] * groups["input"]["rmse"][i+1,j]
            np.testing.assert_allclose(np.hypot(comp, record["orthogonal"]), record["response"], atol=2e-5, rtol=1e-6)
            for k, v in record.items():
                close(totals[tag+"_"+k], v.mean())
                if k in ("error", "same_error"):
                    close(totals[tag+"_"+k+"_count"], v.sum())
        denominator = counts @ eligible.sum(0)
        for k, arr in observed["method"].items():
            diff = np.zeros_like(eligible, dtype=float)
            diff[eligible] = arr-observed["dp"][k]
            close(totals["delta_"+k], diff.sum()/len(j))
            lo, hi = np.percentile((counts @ diff.sum(0))/denominator, [2.5,97.5])
            close(totals["low_"+k], lo)
            close(totals["high_"+k], hi)


def run(directory, complete=False):
    def table(key):
        with (directory / (key + ".csv")).open(encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))

    def record(key):
        return json.loads((directory / (key + ".json")).read_text(encoding="utf-8"))

    cohort, parity, methods = record("cohort"), record("parity"), record("methods")
    ids, y = cohort["ids"], np.asarray(cohort["labels"])
    verify(len(set(ids)) == len(ids) == 200 and np.all(np.bincount(y) == 20), "Class balance changed")
    verify(np.array_equal(y, np.tile(np.arange(10), 20)) and all(k.startswith("test/") for k in ids),
           "Unexpected split or order")
    verify(cohort["dataset"] == parity["dataset"] == directory.name and cohort["arithmetic"] == "strict_fp32"
           and cohort["batch"] == 16 and cohort["fixed_inputs"], "Experiment context changed")
    expected = {"input", "diffpure", "public"}
    if directory.name == "mstar":
        expected.add("scaled")
    if complete:
        stability = record("stability")
        verify(stability["protocol"] == "clean_validation_only" and len(set(stability["ids"])) == 20
               and all(s.startswith("val/") for s in stability["ids"]) and set(ids).isdisjoint(stability["ids"])
               and stability["labels"] == list(range(10))*2, "Wrong stability subset")
        expected.update(("vp_window", "vp_cubic", "spatial", "sum"))
        for name in ("sum", "spatial"):
            verify(stability["rows"][name]["spec"] == methods[name]["spec"]
                   and stability["prior"]["sha256"] == methods[name]["prior"], "Equations changed")
        if directory.name == "cifar10":
            expected.update(("edm_public", "heun_noise", "heun_signal"))
            native = record("heun")
            verify(native["max_error"] <= 1e-6 and native["count"] == 2 and native["model_calls"] == 199
                   and native["source"] == stability["prior"]["commit"] and native["intervals"] == 100,
                   "NVlabs sampler mismatch")
            for mode in ("signal", "noise"):
                method = methods["heun_"+mode]
                verify(method["extra"]["interpretation"] == mode and method["prior"] == stability["prior"]["sha256"],
                       "Wrong native EDM run")
        selection = record("selection")
        check_selection(cohort, stability, selection, methods)
        if selection["selected"] != 1:
            expected.add("calibrated")
        verify(expected == set(methods), "Incomplete method matrix")
    verify(expected.issubset(methods), "Missing public method")
    for name in methods:
        verify(set(methods[name]["files"]) == set(ROUTES), "Missing output digest")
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
    if complete or (directory/"image_audit.json").exists():
        audit = record("image_audit")
        digest = hashlib.sha256(json.dumps(samples, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        verify(audit["n"] == len(samples) and audit["reader"] == cohort["sha256"]
               and audit["dataset"] == directory.name and audit["records"] == digest, "Image replay differs")
        verify(audit["class_differences"] == [], "Review the CPU/GPU classification discrepancies")
        limits = dict(rmse=.0001, ssim=.0001, edge_cos=.0001, paired_rmse=.0001, moved=.0001)
        if directory.name == "mstar":
            limits["bright_iou"] = .0001
        for key, limit in limits.items():
            verify(0 <= audit["max_absolute_difference"][key] <= limit, "Review CPU/GPU differences for "+key)
    exact(summary, ("method", "scope"), ((k, s) for k in methods for s in SCOPES))
    verify(set(methods) == {row["method"] for row in samples}, "Incorrect method list")
    quality = ["rmse", "ssim", "clipped", "moved", "edge_cos", "paired_rmse", "same_prediction"]
    if directory.name == "mstar":
        quality.append("bright_iou")
    hit, groups, predictions = {}, {}, {}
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
        predictions[name] = scores
        groups[name] = {k: np.array([float(r[k]) for r in rows]).reshape(4,-1) for k in quality}
        np.testing.assert_array_equal(groups[name]["same_prediction"], scores == scores[:1])
    if complete or (directory/"response.csv").exists():
        check_response(table, methods, ids, hit, groups, predictions, counts)
    if complete or (directory/"batch.json").exists():
        check_batch(record("batch"), cohort, parity, predictions["public"])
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
    pairs = table("paired")
    refs = {"diffpure", "public", "vp_cubic", "edm_public", "spatial", "heun_signal"} & set(methods)
    exact(pairs, ("method", "reference", "scope"), ((k, b, s) for k in methods for b in refs if k != b for s in SCOPES))
    for row in pairs:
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
    decomp = table("decomposition")
    exact(decomp, ("method",), ((k,) for k in methods))
    for row in decomp:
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
    classes = table("classes")
    exact(classes, ("method","scope","label"), ((k,s,str(l)) for k in methods for s in ("clean","attacked")
                                               for l in range(10)))
    for row in classes:
        verify(row["category"] == cohort["classes"][int(row["label"])], "Class names changed")
        ys = y == int(row["label"])
        matched = hit[row["method"]][SCOPES[row["scope"]]][:, ys]
        verify(matched.size == int(row["n"]) and matched.sum() == int(row["correct"]), "Class totals")
        close(100*matched.mean(), row["accuracy"])
    traces = table("trajectories")
    monitor = (0,20,21,30,40,49,50,55,60,65,70,75,80,81,85,89,90,95,99)
    exact(traces, ("method","scope","index"), ((k,s,str(i)) for k in methods if methods[k]["spec"]
                                               for s in SCOPES for i in monitor))
    for row in traces:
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
        if complete or "views" in row:
            views = len(SCOPES[row["scope"]])*len(ids)
            verify(int(row["views"]) == views and 0 <= int(row["sign_changed_views"]) <= views
                   and float(row["sign_difference"]) <= int(row["sign_changed_views"])/views+1e-6,
                   "Incorrect sign-change denominator")
            if row["method"] in ("public", "calibrated", "scaled") and int(row["guided"]):
                pixels = int(np.prod(cohort["shape"][-2:]))
                close(row["step_rms"], 2*spec["rho"]/spec["reference_batch"]/pixels)
        verify(0 <= float(row["sign_difference"]) <= float(row["within_budget"])+1e-6,
               "Sign changes exceed eligible pixels")
    print(directory.name, len(ids), "unique test IDs,", n, "methods,", len(samples), "verified rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true", help="Require all extra controls and validation records")
    options = parser.parse_args()
    for dataset in ("mstar", "cifar10"):
        run(DOC/dataset, complete=options.complete)
