"""Prespecified development comparisons for the second-stage image objective."""
import argparse
import json

import numpy as np

import tables


def read(folder):
    meta = json.loads((folder/"protocol.json").read_text(encoding="utf-8-sig"))
    summary = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    return meta, summary


def collect(folder, n=413):
    units = (*tables.METRICS, "linf", "res_gap", "other_gap")
    queries, arrays = tables.collect(folder/"items.csv", ("res", "other"), n=n, metrics=units)
    direct = {(v["route"], v["source"]): int(v["correct"]) for v in tables.read_rows(folder/"direct.csv")}
    protocol, summary = read(folder)
    return queries, arrays, direct, protocol, summary


def summarize(run, base, models):
    target = tables.DOC/"signal_comparison"/run
    source = tables.DOC/"joint_val"/base/"6000"
    ids, before, original, protocol, full = collect(source)
    initial = protocol["checkpoint"]["parameters"]
    y = np.array([label for sid, label in ids])
    weights = tables.paired_weights(y)
    rows, values = [], {}
    for model in [base, *models]:
        steps = (6000,) if model == base else (1000, 3000)
        for step in steps:
            if model == base:
                own = "pair"
                arrays, direct, score = before, original, full
            else:
                folder = tables.DOC/"signal_val"/model/str(step)
                queries, arrays, direct, cfg, score = collect(folder)
                if (queries != ids or cfg["model"]["initial"] != initial or cfg["model"]["step"] != step
                        or cfg["inputs"] != protocol["inputs"] or cfg["old"] != protocol["old"]):
                    raise ValueError("Unmatched follow-up")
                own = cfg["method"]
            for (route, opt), vals in arrays.items():
                key = "other" if route == "old" else "res"
                rows.append(dict(model=model, step=step, route=route, variant=opt, trained=own,
                                 n=len(y), current=int((vals["res"] == y).sum()),
                                 old=int((vals["other"] == y).sum()), source=int((vals[key] == y).sum()),
                                 early=direct.get((route, "pair"), ""), low=direct.get((route, "low"), ""),
                                 gap=round(vals[key+"_gap"].mean(), 6), epsilon=round(score["mse"], 8),
                                 **{k: round(vals[k].mean(), 7) for k in (*tables.METRICS, "linf")}))
                if step == steps[-1]:
                    values[model, opt, route] = vals
                    if opt == own:
                        values[model, "native", route] = vals
    tags, columns = [], []
    def add(model, variant, other, control):
        for rt in ("clean", "pgd", "old"):
            a, b = [values[m, k, rt] for m, k in ((model, variant), (other, control))]
            k = "other" if rt == "old" else "res"
            for metric in ("source", "gap", "rmse", "stable_rmse", "dark_rmse", "contrast_rmse", "ssim"):
                if metric == "source":
                    delta = ((a[k] == y)*1.-(b[k] == y)*1.)*100
                else:
                    field = k+"_gap" if metric == "gap" else metric
                    delta = a[field]-b[field]
                diff = -delta if metric.endswith("rmse") else delta
                tags.append(dict(model=model, variant=variant, baseline=other, control=control, route=rt,
                                 metric=metric, n=len(y), better=int((diff > 0).sum()), worse=int((diff < 0).sum())))
                columns.append(delta)
    for i, model in enumerate(models):
        add(model, "native", base, "native")
        for other in models[:i]:
            add(model, "native", other, "native")
        for key in ("off", "mean", "self", "single", "shuffle", "pair_medium", "pair_guard"):
            add(model, "pair", model, key)
    tables.write(target/"scores.csv", rows)
    contrasts = []
    for j in range(0, len(tags), 128):
        contrasts += tables.effects(tags[j:j+128], columns[j:j+128], weights)
    tables.write(target/"paired.csv", contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("base")
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    summarize(args.tag, args.base, args.models)
