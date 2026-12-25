"""Descriptive class-stratified paired intervals from archived per-image decisions."""
import statistics as std

import numpy as np
import torch

from common import (DOC, begin, cached, json_hash, metric, paths, read_csv, reg, ro,
                    tr, write_rows)
from sweep import results


def draws(y, seed=20261225, n=5000):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    return np.hstack([rng.choice(np.flatnonzero(y == label), size=(n, int((y == label).sum())))
                      for label in np.unique(y)]).astype(np.int32)


def paired(first, second, ix):
    d = np.asarray(first, dtype=np.int16)-np.asarray(second, dtype=np.int16)
    lo, hi = np.quantile(100*d[ix].mean(1), [.025, .975])
    return dict(n=len(d), rescue=int((d == 1).sum()), spoiled=int((d == -1).sum()),
                net_pp=round(100*float(d.mean()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    _, deep, y, ids, _ = cached(spec)
    labels = y["test"].numpy()
    ix = draws(labels)
    rows, values = [], []
    for method in ("dm_180", "dm_220", "dm_260"):
        train, test = [results(spec, method, k) for k in ("train", "test")]
        assert train["ids"] == ids["train"] and test["ids"] == ids["test"]
        pred = {}
        for layers in ("1", "2", "3", "4", "123", "1234"):
            model = ro.SemanticReference(reg.select(train["stats"]["clean"], layers), deep)
            for rt, v in test["stats"].items():
                estimate = model(reg.select(v, layers))
                pred[rt, layers] = fc(estimate).argmax(1).numpy()
        recorded = read_csv(DOC/"sweep_test.csv")
        for rt in test["stats"]:
            for layers in ("1", "2", "3", "4", "123", "1234"):
                old = [p for p in recorded if p["layers"] == layers and p["method"] == method and
                       p["route"] == rt]
                assert len(old) == 1 and int(old[0]["correct"]) == int((pred[rt, layers] == labels).sum())
            for layers in ("123", "1234"):
                for other in ("1", "2", "3", "4"):
                    rows.append(dict(method=method, route=rt, primary=layers, reference=other,
                                     **paired(pred[rt, layers] == labels, pred[rt, other] == labels, ix)))
            for i, sid in enumerate(test["ids"]):
                values.append(dict(method=method, route=rt, sample=sid, label=int(labels[i]),
                                   **{f"layer_{k}": int(pred[rt, k][i]) for k in ("1", "2", "3", "4", "123", "1234")}))
    write_rows(DOC/"layers_paired.csv", rows)
    write_rows(DOC/"layers_items.csv", values)

    table = read_csv(DOC/"embedding_scores.csv")
    rollup = []
    for model in dict.fromkeys(r["mode"] for r in table):
        for split, route in dict.fromkeys((r["split"], r["route"]) for r in table):
            vals = [float(r["pct"]) for r in table if r["mode"] == model and r["split"] == split
                    and r["route"] == route]
            assert len(vals) == 3
            rollup.append(dict(mode=model, split=split, route=route, seeds=len(vals),
                               mean=round(std.mean(vals), 4), sd=round(std.stdev(vals), 4)))
    write_rows(DOC/"embedding_summary.csv", rollup)
    pred = {}
    for filename in ("sweep_test_pred", "cnn_180_test_pred", "cheap_test_pred"):
        if not (DOC/(filename+".csv")).exists():
            continue
        for row in read_csv(DOC/(filename+".csv")):
            key = row["route"], row["sample"]
            pred.setdefault(key, {}).update(row)
    for row in read_csv(DOC/"neighbor_items.csv"):
        if row["split"] == "test":
            key = row["route"], row["sample"]
            pred[key].update({k: row[k] for k in ("knn1", "linear", "drop_near_50", "drop_random_50")})
    drops = []
    for rt in ("clean", "pgd", "aa"):
        group = [pred[rt, sid] for sid in ids["test"]]
        assert [int(r["label"]) for r in group] == labels.tolist()
        hit = {m: (np.array([int(r[m]) for r in group]) == labels) for m in group[0]
               if m not in ("label", "route", "sample")}
        for base in ("dm_180", "dm_220"):
            for name, right in hit.items():
                drops.append(dict(route=rt, method=name, reference=base,
                                  **paired(right, hit[base], ix)))
    write_rows(DOC/"source_paired.csv", drops)


if __name__ == "__main__":
    main()
