"""Independent checks and stratified paired intervals based on original chip identifiers."""
from __future__ import annotations

import csv

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash
from .. import cross_read as cr
from ..resources import read_json
from . import evaluation as ev, protocol as proto, summary

BOOTSTRAP_SEED = 76092
SAMPLES = 5000


def indices(n):
    if n <= 0 or n % 10:
        raise ValueError("Expected interleaved ten-class order")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return (rng.integers(n//10, size=(SAMPLES, n))*10+np.arange(n)%10).astype(np.int32)


def interval(diff, draws):
    """Difference of means. A draw includes the same number of chips of every class."""
    values = np.asarray(diff, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or draws.shape[1] != len(values):
        raise ValueError("Invalid paired comparison")
    low, high = np.quantile(values[draws].mean(1), [.025, .975])
    return dict(delta=float(values.mean()), low=float(low), high=float(high))


def read_cache(plan, cfg):
    report = summary.verify(plan)
    folder = proto.root(cfg)/plan
    if report["protocol"]["script"] != file_hash(ev.__file__):
        raise ValueError("The score implementation changed")
    if report["summarizer"] != file_hash(summary.__file__):
        raise ValueError("Rerun the CPU summary after a code change")
    data = {}
    for name in report["protocol"]["methods"]:
        record = read_json(folder/(name+".json"))
        path = folder/(name+".pt")
        if record["order"] != report["protocol"] or record["sha256"] != file_hash(path):
            raise ValueError("Unexpected cached method data")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["order"] != report["protocol"] or saved["name"] != name:
            raise ValueError("Wrong run in cache")
        data[name] = saved["values"]
    return report, data


def independent(raw, method, source, labels):
    """Recompute strict intersection with numpy and explicit clean-input eligibility."""
    reader = cr.RESNET if source == "clean" else source
    old = raw["metrics"][source]
    now = method["metrics"][source]
    truth = raw["metrics"]["clean"][reader].numpy() == labels
    eligible = truth & (old[reader].numpy() != labels)
    correct = now[reader].numpy() == labels
    clean_ok = method["metrics"]["clean"][reader].numpy() == labels
    per_metric = {key: (now[key].numpy() < old[key].numpy() if key == "rmse" else
                       now[key].numpy() > old[key].numpy()) for key in ev.QUALITY}
    improved = np.logical_and.reduce(list(per_metric.values()))
    all_ok = np.logical_and.reduce([now[key].numpy() == labels for key in cr.READERS])
    others = np.logical_and.reduce([now[key].numpy() == labels for key in cr.READERS if key != reader])
    result = dict(eligible=eligible, correct=correct, improved=improved, strict=eligible & correct & improved,
                  clean_lost=truth & ~clean_ok, all_correct=all_ok, others_all=others,
                  all_strict=eligible & all_ok & improved, both=clean_ok & correct)
    result.update({k: now[k].numpy() for k in (*ev.QUALITY, "change")})
    if source != "clean":
        state = method["paths"][source, 20]
        for metric in ("gain", "bias_gain", "error_gain", "residual_rms"):
            result[metric] = state[metric].numpy()
        np.testing.assert_allclose(result["gain"]+result["bias_gain"], result["error_gain"], atol=1.e-5, rtol=0)
    return result


def contrasts(group, source, draws):
    comparisons = [(a, b) for a, b in (("paired", "local"), ("paired", "direction"), ("paired", "joint"),
                                        ("direction", "joint"), ("local", "joint"))]
    comparisons.extend((method, "joint") for method in group if method.startswith("joint_"))
    comparisons.append(("input", "joint"))
    for a, b in comparisons:
        if a not in group or b not in group:
            continue
        for key in ("correct", "strict", "improved", "clean_lost", "all_correct", "others_all", *ev.QUALITY,
                    "gain", "bias_gain", "error_gain", "residual_rms"):
            if key not in group[a]:
                continue
            left, right = group[a][key], group[b][key]
            diff = right.astype(np.float64)-left.astype(np.float64)
            units = "pp" if left.dtype == np.bool_ else "value"
            yield dict(source=source, first=a, second=b, metric=key, units=units,
                       **interval(diff*(100 if units == "pp" else 1), draws))


def run(cfg, plan):
    report, groups = read_cache(plan, cfg)
    n = report["protocol"]["count"]
    y = np.arange(n)%10
    with (proto.RESULTS/(plan+".csv")).open(encoding="utf-8") as f:
        rows = {(r["method"], r["source"]): r for r in csv.DictReader(f)}
    draws = indices(n)
    intervals = []
    for source, items in report["predictions"].items():
        per_method = {}
        for name, preds in items.items():
            method = groups[name]
            record = per_method[name] = independent(groups["input"], method, source, y)
            row = rows[name, source]
            for metric, values in record.items():
                actual = values.sum() if values.dtype == np.bool_ else values.astype(np.float64).mean()
                if abs(float(row[metric])-actual) > 1.e-7:
                    raise ValueError(f"{plan}/{name}/{source}/{metric}: failed audit")
            for k in cr.READERS:
                original = method["metrics"][source][k].numpy()
                if (preds[k] != "".join(map(str, original)) or (original == y).sum() != int(row[k])):
                    raise ValueError(f"{name}/{source}/{k}: wrong decisions")
            for k in ("strict", "improved"):
                if preds[k] != "".join(map(str, record[k].astype(int))):
                    raise ValueError("Unmatched image-quality indicators")
        intervals.extend(contrasts(per_method, source, draws))
    path = proto.RESULTS/(plan+"_intervals.csv")
    proto.save_csv(path, intervals)
    audit = dict(scope="matched_class_stratified_chip_resampling", rows=len(rows), comparisons=len(intervals),
                 draws=SAMPLES, seed=BOOTSTRAP_SEED, code=file_hash(__file__), intervals=file_hash(path),
                 tables=report["tables"])
    atomic_json(proto.RESULTS/(plan+"_audit.json"), audit)
    print("audited", plan, len(rows), "rows", len(intervals), "paired estimates")
    return groups
