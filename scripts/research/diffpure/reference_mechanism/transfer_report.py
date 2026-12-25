"""Audit transfer to an uninvolved reader, and differences from fixed guidance. No model calls."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/reference_mechanism/results"
FOLDER = DOC/"transfer"
CACHE = Path(__file__).resolve().parents[4]/"outputs/diffpure/diagnostics/reference_mechanism_20261225/transfer"


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (FOLDER/(name+".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(delta, ix):
    lo, hi = np.quantile(delta[ix].mean(1), [.025, .975])
    return round(float(delta.mean()), 6), round(float(lo), 6), round(float(hi), 6)


def evaluate(partial=False):
    meta = json.loads((FOLDER/"protocol.json").read_text(encoding="utf-8"))
    data = {}
    runtime = []
    for plan in meta["plans"]:
        file = FOLDER/f"{plan}.csv"
        if partial and not file.exists():
            continue
        rows = load_csv(file)
        for r in rows:
            key = r["method"], r["route"]
            data.setdefault(key, []).append(r)
        log = CACHE/plan/"complete.json"
        if log.exists():
            record = json.loads(log.read_text(encoding="utf-8"))
            runtime.append(dict(plan=plan, seconds=record["seconds"], peak=record["peak"]))
    ids = [r["sample"] for r in data["ddim", "clean"]]
    labels = np.array([int(r["label"]) for r in data["ddim", "clean"]])
    assert len(set(ids)) == len(ids) == 200 and np.all(np.bincount(labels) == 20)
    rng = np.random.default_rng(20261225)
    ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
    scores, fidelity, paired, effects = [], [], [], []
    names = list(dict.fromkeys(k[0] for k in data))
    for route in meta["routes"]:
        def field(name, key, dtype=float):
            return np.array([dtype(r[key]) for r in data[name, route]])
        ref = field("ddim", "reference", int)
        base = field("ddim", "resnet", int) == labels
        for name in names:
            rows = data[name, route]
            assert [r["sample"] for r in rows] == ids
            assert np.array_equal(field(name, "label", int), labels)
            assert np.array_equal(field(name, "reference", int), ref)
            last = field(name, "last_reference", int)
            pred = field(name, "resnet", int)
            d = pred == labels
            effects.append(dict(route=route, method=name, first=int((ref == labels).sum()),
                                last=int((last == labels).sum()), n=len(d),
                                switches=round(float(field(name, "switches").mean()), 3),
                                first_to_wrong=int(((ref == labels) & (last != labels)).sum()),
                                first_to_correct=int(((ref != labels) & (last == labels)).sum()),
                                agrees_first=int((pred == ref).sum()), agrees_last=int((pred == last).sum()),
                                available=int((~base & (ref == labels)).sum()),
                                used=int((~base & (ref == labels) & d).sum()),
                                corrupted=int((base & (ref == labels) & ~d).sum())))
            for key in ("rmse", "ssim", "edge_cos", "bright_iou", "cosine", "change", "reference_cos"):
                arr = field(name, key)
                delta, lo, hi = interval(arr-field("ddim", key), ix)
                fidelity.append(dict(route=route, method=name, metric=key, n=len(arr),
                                     mean=round(float(arr.mean()), 6), delta=delta, lo=lo, hi=hi))
            for reader in ("resnet", "mobile"):
                correct = field(name, reader, int) == labels
                scores.append(dict(route=route, method=name, reader=reader, n=len(correct),
                                   correct=int(correct.sum()), pct=round(100*float(correct.mean()), 2)))
                for other in ("raw", "ddim", "ramp", "flat", "late", "joint"):
                    if other != "joint" and other not in names:
                        continue
                    if other == "joint" and reader == "mobile":
                        continue
                    rival = (ref == labels if other == "joint" else field(other, reader, int) == labels)
                    delta, lo, hi = interval((correct.astype(float)-rival)*100, ix)
                    paired.append(dict(route=route, method=name, reader=reader, baseline=other,
                                       gain=int((correct & ~rival).sum()), loss=int((~correct & rival).sum()),
                                       delta=delta, lo=lo, hi=hi))
        print(route, "first", int((ref == labels).sum()),
              {n: [r["correct"] for r in scores if r["route"] == route and r["method"] == n]
               for n in names})
    if not partial:
        write("scores", scores)
        write("paired", paired)
        write("feedback", effects)
        write("fidelity", fidelity)
        if len(runtime) == len(meta["plans"]):
            write("runtime", runtime)


if __name__ == "__main__":
    evaluate("--partial" in sys.argv[1:])
