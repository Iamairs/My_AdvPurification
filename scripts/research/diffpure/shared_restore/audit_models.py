"""Report validation-only component contrasts at the last update, including independent reruns."""
import argparse
import numpy as np

import tables


def paired(names, tag):
    dest = tables.DOC/"joint_comparison"/tag
    measures = (*tables.METRICS, "res_gap", "other_gap", "linf")
    reference = None
    data = {}
    stats = []
    for run in names:
        folder = tables.DOC/"joint_val"/run/"6000"
        ids, arrays = tables.collect(folder/"items.csv", ("res", "other"), n=413, metrics=measures)
        if reference is None:
            reference = ids
        if reference != ids:
            raise ValueError("Wrong validation individuals")
        y = np.array([label for sid, label in ids])
        direct = {}
        if (folder/"direct.csv").exists():
            for r in tables.read_rows(folder/"direct.csv"):
                direct[r["route"], r["source"]] = int(r["correct"])
        for (rt, method), vals in arrays.items():
            src = "other" if rt == "old" else "res"
            setting = dict(run=run, condition=method, route=rt, n=len(y))
            row = dict(**setting, res=int((vals["res"] == y).sum()), other=int((vals["other"] == y).sum()),
                       corresponding=int((vals[src] == y).sum()), gap=round(vals[src+"_gap"].mean(), 6),
                       early=direct.get((rt, "pair"), ""), low=direct.get((rt, "low"), ""))
            stats.append(dict(**row, **{k: round(float(vals[k].mean()), 6) for k in measures}))
            key = run if method in ("pair", "low") else run+"_"+method
            data[rt, key] = vals
    weights = tables.paired_weights(y)
    tags, columns = [], []
    for new in names:
        comparisons = list(names[:names.index(new)])
        comparisons += [new+"_"+k for k in ("off", "mean", "self", "single", "shuffle") if ("clean", new+"_"+k) in data]
        for old in comparisons:
            for route in ("pgd", "old", "clean"):
                src = "other" if route == "old" else "res"
                a, b = [data[route, nm] for nm in (new, old)]
                for metric in ("source", "gap", "rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse"):
                    if metric == "source":
                        delta = ((a[src] == y)*1.-(b[src] == y)*1.)*100
                    else:
                        label = src+"_gap" if metric == "gap" else metric
                        delta = a[label]-b[label]
                    diff = -delta if metric.endswith("rmse") else delta
                    tags.append(dict(route=route, method=new, baseline=old, metric=metric, n=len(y),
                                     better=int((diff > 0).sum()), worse=int((diff < 0).sum())))
                    columns.append(delta)
    tables.write(dest/"scores.csv", stats)
    tables.write(dest/"paired.csv", tables.effects(tags, columns, weights))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    paired(args.models, args.tag)
