"""Audit all fixed-input observations before rendering paired summaries."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DEST = ROOT / "docs/research/diffpure/trajectory_reference/results/schedule"
CACHE = ROOT / "outputs/diffpure/diagnostics/trajectory_reference_20261223/schedule"
ROUTES = ("clean", "pgd", "aa")
PLANS = [f"A{i}" for i in range(1, 8)] + [f"B{i}" for i in range(7)]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows, folder):
    with (folder/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return round(float(np.mean(values)), 6)


def evaluate(plans, confirm=False):
    folder = DEST/"confirm" if confirm else DEST
    ids = json.loads((folder/("protocol.json" if confirm else "A.json")).read_text(encoding="utf-8"))["ids"]
    control = "B0" if confirm else "A1"
    assert len(set(ids)) == len(ids) == 100
    archive = {(r["route"], r["sample"]): r
               for r in read(DEST.parent/"fixed/test_images.csv")}
    obs, runtime = {}, []
    for plan in plans:
        items = read(folder/(plan+".csv"))
        assert len(items) == 3*len(ids)
        for route in ROUTES:
            part = [r for r in items if r["route"] == route]
            assert [r["sample"] for r in part] == ids
            for r in part:
                a = archive[route, r["sample"]]
                assert r["label"] == a["label"] and r["method"] == plan
                assert 0 <= int(r["pred"]) < 10 and 0 <= int(r["native"]) < 10
                assert 0 <= float(r["rms"]) <= float(r["max_delta"]) <= 255
                assert 0 <= float(r["error"]) <= 255
                if plan in ("A1", "B0"):
                    assert r["pred"] == a["pred_ddim"] and float(r["max_delta"]) == 0
                if plan.startswith("B"):
                    assert r["reference"] == a["pred_joint"]
                    assert 0 <= float(r["gain"]) <= 1
                if plan == "B1":
                    assert float(r["max_delta"]) <= 6.001
            obs[plan, route] = part
        log = CACHE/plan/"completed.json"
        if not confirm and log.exists():
            stats = json.loads(log.read_text(encoding="utf-8"))
            for route in ROUTES:
                assert stats["hits"][route] == sum(r["pred"] == r["label"] for r in obs[plan, route])
            runtime.append(dict(method=plan, seconds=stats["elapsed"], peak_mib=stats["peak_mib"]))

    rng = np.random.default_rng(20261225)
    y = np.array([int(r["label"]) for r in obs[control, "clean"]])
    assert np.all(np.bincount(y, minlength=10) == 10)
    draws = np.hstack([rng.choice(np.flatnonzero(y == c), size=(10000, 10)) for c in range(10)])
    summary, paired, conflicts = [], [], []
    for route in ROUTES:
        baseline = obs[control, route]
        assert [int(r["label"]) for r in baseline] == y.tolist()
        pred = {p: np.array([int(r["pred"]) for r in obs[p, route]]) for p in plans}
        for tag in ("joint", "edited", "raw"):
            pred[tag] = np.array([int(archive[route, s]["pred_"+tag]) for s in ids])
        hits = {p: (v == y) for p, v in pred.items()}
        for p in plans:
            part = obs[p, route]
            hit, base, ref = hits[p], hits[control], hits["joint"]
            summary.append(dict(method=p, route=route, n=len(ids), correct=int(hit.sum()),
                                native=sum(r["native"] == r["label"] for r in part),
                                rms_vs_A1=mean([float(r["rms"]) for r in part]),
                                rmse_clean=mean([float(r["error"]) for r in part]),
                                max_change=max(float(r["max_delta"]) for r in part),
                                mean_gain=mean([float(r.get("gain", 1)) for r in part])))
            if p.startswith("B"):
                conflicts.append(dict(method=p, route=route, reference_correct=int(ref.sum()),
                                      can_rescue=int((~base & ref).sum()),
                                      rescued=int((~base & ref & hit).sum()),
                                      both_right=int((base & ref).sum()),
                                      spoiled=int((base & ref & ~hit).sum()),
                                      matches_reference=int((pred[p] == pred["joint"]).sum())))
            references = [control, "A4", "A5", "A6", "A7", "B1", "B3", "joint", "edited", "raw"]
            for key in (name for name in references if name in hits):
                delta = hit.astype(int)-hits[key].astype(int)
                lo, hi = np.quantile(100*delta[draws].mean(1), [.025, .975])
                paired.append(dict(method=p, route=route, baseline=key,
                                   gain=int((delta == 1).sum()), loss=int((delta == -1).sum()),
                                   change_pp=round(100*mean(delta), 3),
                                   ci_low=round(float(lo), 3), ci_high=round(float(hi), 3),
                                   different_predictions=int((pred[p] != pred[key]).sum())))
    if plans == PLANS or confirm:
        write("summary", summary, folder)
        write("paired", paired, folder)
        write("conflicts", conflicts, folder)
        if len(runtime) == len(plans):
            write("runtime", runtime, folder)
    for p in plans:
        print(p, [(s["correct"], s["native"], round(s["rms_vs_A1"], 3))
                  for s in summary if s["method"] == p])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Check completed plans, without exporting")
    args = parser.parse_args()
    evaluate([p for p in PLANS if (DEST/f"{p}.csv").exists()] if args.partial else PLANS)
    if not args.partial and (DEST/"confirm/complete.json").exists():
        evaluate([p for p in PLANS if p.startswith("B")], confirm=True)
