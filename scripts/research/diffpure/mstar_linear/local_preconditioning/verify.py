"""Recompute metrics from released numeric rows without MSTAR, networks, CUDA or caches."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT/"docs/research/diffpure/mstar_linear/local_preconditioning/results"
READERS = ("resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(subdir):
    folder = BASE/subdir
    with (folder/"protocol.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    filename = folder/"chips.csv.gz"
    assert hashlib.sha256(filename.read_bytes()).hexdigest() == summary["details"]
    info = summary["common"]
    n = info["n"]
    y = np.array(info["labels"])
    assert n == len(y) == len(set(info["ids"]))
    assert all(s.startswith(("val/" if info["split"] == "pilot" else info["split"]+"/")) for s in info["ids"])
    if info["split"] == "test":
        assert n == 200 and len(info["groups"]) == 10 and not set(info["ids"]) & set(
            json.loads((BASE.parents[1]/"cross_attack/results/protocol.json").read_text(encoding="utf-8"))["ids"])
        assert np.array_equal(np.arange(n) % 10, y)
        assert hashlib.sha256(json.dumps(info["ids"], ensure_ascii=False).encode()).hexdigest() == (
            "4a4f70c826a6ee279c2bd9fa865f5c5c83d7996fd278aed5ecbef8defe823ae7")
    items = defaultdict(lambda: defaultdict(list))
    with gzip.open(filename, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            metrics = items[row.pop("run"), row.pop("group")]
            assert int(row.pop("index")) == len(metrics["rmse"])
            for k, v in row.items():
                if v != "":
                    metrics[k].append(float(v))
    assert len(items) == len(info["groups"])*len(summary["runs"])
    for metrics in items.values():
        for k, v in metrics.items():
            a = np.asarray(v)
            assert a.shape == y.shape and np.isfinite(a).all()
            metrics[k] = a
        np.testing.assert_allclose(metrics["mse"], metrics["rmse"]**2, atol=.0005, rtol=1.e-5)
    saved = {(r["run"], r["source"]+"/"+r["attack"]): r for r in rows(folder/"results.csv")}
    pooled = {}
    for variant in summary["runs"]:
        data = defaultdict(list)
        c = items[variant, "clean"]
        for key in sorted(set(info["groups"])-{"clean"}):
            r, out = items["raw_120", key], items[variant, key]
            label = key.split("/")[0]
            read = [out[k] == y for k in READERS if k != label]
            orig = items["raw_120", "clean"][label] == y
            eligible = orig & (r[label] != y)
            yes = out[label] == y
            pair = (out["ssim"] > r["ssim"]) & (out["rmse"] < r["rmse"])
            improved = pair & (out["edge_cos"] > r["edge_cos"]) & (out["bright_iou"] > r["bright_iou"])
            all_ok = np.all(read, axis=0) & yes
            calc = dict(origin=yes, others=np.mean(read, axis=0), all_correct=all_ok,
                        eligible=eligible, clean=c[label] == y, recovered=eligible & yes,
                        lost_clean=orig & (c[label] != y), improved_pair=eligible & yes & pair,
                        strict=eligible & yes & improved, all_strict=eligible & all_ok & improved,
                        clean_before=orig, changed_wrong=~yes & (r[label] == y), improved=improved,
                        **{k: v for k, v in out.items() if k not in READERS})
            np.testing.assert_allclose(out["mse"], c["mse"]+out["residual"]+out["cross"],
                                       rtol=1e-5, atol=.0005)
            ref = saved[variant, key]
            assert set(ref)-{"run", "source", "attack", "n"} == set(calc)
            for k, v in calc.items():
                np.testing.assert_allclose(np.mean(v), float(ref[k]), atol=1.e-6, rtol=1.e-6)
                data[k].append(v)
        pooled[variant] = {k: np.mean(v, axis=0) for k, v in data.items()}
    for row in rows(folder/"macro.csv"):
        for k, v in pooled[row["run"]].items():
            np.testing.assert_allclose(np.mean(v), float(row[k]), atol=1.e-6, rtol=1.e-6)
    for r in rows(folder/"clean.csv"):
        original = items["raw_120", "clean"][r["reader"]] == y
        out = items[r["run"], "clean"][r["reader"]] == y
        assert np.sum(original & ~out) == int(r["lost"]) and np.sum(~original & out) == int(r["fixed"])
        assert int(out.sum()) == int(r["after"]) and int(original.sum()) == int(r["before"])
    if summary["bootstrap"]:
        b = summary["bootstrap"]
        rng = np.random.default_rng(b["seed"])
        samples = rng.integers(n//10, size=(b["samples"], n))*10+np.arange(n)%10
        for r in rows(folder/"intervals.csv"):
            metric = r["metric"]
            diff = pooled[r["second"]][metric]-pooled[r["first"]][metric]
            ci = np.quantile(diff[samples].mean(1), [.025, .975])
            np.testing.assert_allclose([diff.mean(), *ci], [float(r[k]) for k in ("delta", "low", "high")],
                                       atol=2.e-6, rtol=1.e-6)
    for row in rows(folder/"structure.csv"):
        mse = float(row["mse"])
        np.testing.assert_allclose(mse, items[row["run"], row["group"]]["mse"].mean(), atol=.001)
        np.testing.assert_allclose(mse, sum(float(row[k]) for k in ("mean_error", "scale_error", "alignment_error")),
                                   atol=.001)
    print(subdir, "verified", len(summary["runs"]), "methods", n, "chips", len(saved), "attack groups")


def base_checks():
    for r in rows(BASE/"trajectory.csv"):
        np.testing.assert_allclose(float(r["total"]), sum(float(r[k]) for k in ("clean", "remaining", "cross")),
                                   atol=.0005)
    moments = rows(BASE/"linear.csv")
    assert len(moments) == 80
    for row in moments:
        for other in ("common", "gaussian", "random", "matched"):
            np.testing.assert_allclose(float(row[other])-float(row["paired"]), float(row[other+"_delta"]),
                                       atol=1.e-6)
    print("verified paired trajectory with 4 window settings and 20 steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*")
    args = parser.parse_args()
    base_checks()
    for study in args.folders or sorted(f.parent.name for f in BASE.glob("*/chips.csv.gz")):
        check(study)
