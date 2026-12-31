"""Paired intervals on previously audited numeric records. No images or models are loaded."""
from collections import defaultdict
import argparse
import csv
import gzip

import numpy as np

from verify_more import BASE, digest, match, record, rows


def save(path, table):
    with (BASE/path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def compare(a, b, draws):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not a.shape == b.shape == (draws.shape[1],) or not np.isfinite(b-a).all():
        raise ValueError("Samples must be paired")
    low, high = np.quantile((b-a)[draws].mean(1), [.025, .975])
    return dict(n=len(a), first_mean=a.mean(), second_mean=b.mean(), delta=(b-a).mean(), low=low, high=high)


def stratified():
    info = record("test/protocol.json")
    spec = info["bootstrap"]
    rng = np.random.default_rng(spec["seed"])
    return rng.integers(20, size=(spec["samples"], 200))*10+np.arange(200) % 10


def repeat():
    first, second = (record(k+"/protocol.json") for k in ("test", "repeat"))
    for k in ("ids", "labels", "groups", "readers", "batch", "arithmetic"):
        assert first["common"][k] == second["common"][k]
    assert first["common"]["fields"] != second["common"]["fields"]
    assert first["common"]["seed"] == 101010 and second["common"]["seed"] == 106010
    assert first["runs"] == second["runs"]
    y = np.array(first["common"]["labels"])
    assert np.array_equal(y, np.arange(200) % 10)
    groups = sorted(set(first["common"]["groups"])-{"clean"})
    data = defaultdict(lambda: defaultdict(list))
    for experiment in ("test", "repeat"):
        with gzip.open(BASE/experiment/"chips.csv.gz", "rt", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                source = "resnet18" if r["group"] == "clean" else r["group"].split("/")[0]
                target = data[experiment, r["run"], r["group"]]
                assert len(target["pred"]) == int(r["index"])
                target["pred"].append(int(r[source]))
                for k in ("ssim", "rmse", "bright_iou", "edge_cos"):
                    target[k].append(float(r[k]))
                target["origin"].append(float(int(r[source]) == y[int(r["index"])]))
                target["others"].append(np.mean([int(r[reader]) == y[int(r["index"])]
                                                  for reader in first["common"]["readers"] if reader != source]))
    values = {}
    labels = ("origin", "others", "rmse", "ssim", "bright_iou", "edge_cos")
    stability = []
    for method in first["runs"]:
        for key in labels+("pred",):
            values[method, key] = np.array([[data[exp, method, g][key] for g in groups]
                                            for exp in ("test", "repeat")])
        pred = values[method, "pred"]
        assert pred.shape == (2, 9, 200)
        stability.append(dict(run=method, first_accuracy=(pred[0] == y).mean(), second_accuracy=(pred[1] == y).mean(),
                              both_correct=((pred[0] == y) & (pred[1] == y)).mean(),
                              both_wrong=((pred[0] != y) & (pred[1] != y)).mean(),
                              same_prediction=(pred[0] == pred[1]).mean()))
    for j, exp in enumerate(("test", "repeat")):
        for row in rows(exp+"/macro.csv"):
            for k in labels:
                match(row[k], values[row["run"], k][j].mean())
    table, draws = [], stratified()
    for method in first["runs"]:
        for k in labels:
            ref, other = (values[m, k].mean((0, 1)) for m in ("direct_120", method))
            table.append(dict(first="direct_120", second=method, metric=k, **compare(ref, other, draws)))
    save("repeat/combined.csv", table)
    save("repeat/stability.csv", stability)
    print("paired over both fields", len(table), "rows")


def adaptive():
    meta = record("adaptive/protocol.json")
    test = record("test/protocol.json")["common"]
    assert digest(test["ids"]) == meta["ids"] and meta["count"] == 200
    values = defaultdict(lambda: defaultdict(list))
    for row in rows("adaptive/scores.csv"):
        index = int(row["index"])
        target = values[row["method"], row["condition"]]
        assert len(target["expected_single"]) == index and int(row["label"]) == test["labels"][index]
        target["expected_single"].append(int(row["correct_draws"])/meta["draws"])
        target["mean_logits"].append(float(row["mean_logits"] == row["label"]))
        target["ssim"].append(float(row["mean_ssim"]))
    table, draws = [], stratified()
    for a, b in [(("direct", g), ("paired", g)) for g in ("clean", "fixed", "adaptive")]+[
            ((m, "fixed"), (m, "adaptive")) for m in ("direct", "paired")]:
        for k in ("expected_single", "mean_logits", "ssim"):
            table.append(dict(first="/".join(a), second="/".join(b), metric=k,
                              **compare(values[a][k], values[b][k], draws)))
    save("adaptive/intervals.csv", table)
    print("independently scored adaptive", len(table), "rows")


def external():
    meta = record("external_120/protocol.json")
    data = defaultdict(lambda: defaultdict(list))
    for row in rows("external_120/tiles.csv"):
        block = data[row["dataset"], row["mode"], row["method"]]
        assert int(row["index"]) == len(block["ssim"])
        for k in ("ssim", "rmse", "edge_cos", "bright_iou"):
            block[k].append(float(row[k]))
    table = []
    for (source, mode, method), item in data.items():
        n = meta[source]["n"]
        draws = np.random.default_rng(401111).integers(n, size=(5000, n))
        if method == "direct":
            continue
        for k, values in item.items():
            table.append(dict(dataset=source, mode=mode, first="direct", second=method, metric=k,
                              **compare(data[source, mode, "direct"][k], values, draws)))
    save("external_120/intervals.csv", table)
    print("external pairs per source tile", len(table), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=["repeat", "adaptive", "external"])
    for task in parser.parse_args().tasks:
        {"repeat": repeat, "adaptive": adaptive, "external": external}[task]()
