"""Paired development analysis of how much the fixed spatial signal actually changes the image."""
import numpy as np

import alignment
import spatial_eval as run
import study as s
import tables


ROUTES = ("clean", "pgd", "old")
FEATURES = ("input_grid", "output_grid", "low_grid", "high_grid", "high_output", "low_output", "difference")


def collect():
    readers = ("res", "other")
    ids, foundation = tables.collect(tables.DOC/"foundation/items.csv", readers, n=413)
    parent = tables.DOC/"fidelity_val"/run.train.PARENT/"3000"
    original, primary = tables.collect(parent/"items.csv", readers, n=413)
    if ids != original:
        raise ValueError("Check original sample ids")
    predictions = tables.read_rows(parent/"estimates.csv")
    direct, stats, features, time = {}, {}, {}, {}
    for route in ROUTES:
        rows = [r for r in predictions if r["route"] == route and r["source"] == "pair"]
        if [(r["sample"], int(r["label"])) for r in rows] != ids:
            raise ValueError("Unpaired global descriptor predictions")
        direct[route] = np.asarray([int(r["predicted"]) for r in rows])
        stats[route, "integrated"] = primary[route, "pair"]
    for mode in run.spatial.MODES:
        dest = run.DEST/run.train.name(mode)
        cfg, done = [s.read(dest/f"{k}.json") for k in ("protocol", "complete")]
        variants = run.methods(mode, True)
        if (cfg["plan"] != s.sha(run.train.PLAN) or cfg["options"] != variants or cfg["code"] != run.code()
                or done["protocol"] != s.json_hash(cfg) or done["n"] != len(ids)*3*len(variants)
                or any(s.sha(dest/f"{k}.csv") != h for k, h in done["hashes"].items())):
            raise ValueError("Changed spatial evaluation")
        current, v = tables.collect(dest/"items.csv", readers, n=413, metrics=(*tables.METRICS, "linf"))
        queries, f = tables.collect(dest/"features.csv", ("predicted",), n=413, metrics=FEATURES)
        if (current != ids or queries != ids or set(v) != set(f)
                or set(v) != {(rt, m) for rt in ROUTES for m in variants}):
            raise ValueError("Missing or repeated evaluations")
        for (rt, method), vals in f.items():
            if (not np.array_equal(vals["predicted"], direct[rt]) or max(v[rt, method]["linf"]) > 8.001
                    or variants[method] == "aligned" and vals["difference"].any()):
                raise ValueError("Changed global predictions, broken bound or invalid comparison")
            for k in ("input_grid", "high_grid", "low_grid"):
                if features and not np.array_equal(features[rt, "grid_continue"][k], vals[k]):
                    raise ValueError("Grid reference changed")
        stats.update(v)
        features.update(f)
        time[next(iter(variants))] = {int(r["batch"]): float(r["ms"]) for r in tables.read_rows(dest/"latency.csv")}
    return ids, foundation, direct, stats, features, time


def measure(y, base, value, reader):
    correct, before = value[reader] == y, base[reader] == y
    full, local = alignment.improved(base, value)
    five = full & local
    gained, lost = correct & ~before, ~correct & before
    return dict(correct=correct, five=five, joint=gained & five, gained=gained, lost=lost)


def summary():
    ids, foundation, direct, stats, features, cost = collect()
    labels = np.asarray([v for _, v in ids])
    scores, overview, values = [], [], {}
    methods = sorted({m for rt, m in stats})
    counts = ("correct", "five", "joint", "gained", "lost")
    for method in methods:
        record = dict(method=method)
        for route in ROUTES:
            reader = "other" if route == "old" else "res"
            base, v = foundation[route, "raw"], stats[route, method]
            metrics = measure(labels, base, v, reader)
            fields = {k: int(t.sum()) for k, t in metrics.items()}
            continuous = {k: v[k] for k in tables.METRICS}
            hidden = {k: features[route, method][k] for k in FEATURES} if method != "integrated" else {}
            values[route, method] = dict(**metrics, **continuous, **hidden)
            averages = {k: round(float(x.mean()), 8) for k, x in {**continuous, **hidden}.items()}
            teacher_counts = {k: int((v[k] == labels).sum()) for k in ("res", "other")}
            scores.append(dict(route=route, method=method, reader=reader, n=len(labels),
                               predicted=int((direct[route] == labels).sum()), **fields, **teacher_counts,
                               **{k: averages.get(k, "") for k in (*tables.METRICS, *FEATURES)}))
            record[route] = fields["correct"]
            record[route+"_joint"] = fields["joint"]
            record[route+"_five"] = fields["five"]
            record[route+"_rmse"] = averages["rmse"]
            record[route+"_grid"] = averages.get("output_grid", "")
            record[route+"_change"] = averages.get("difference", "")
        overview.append(dict(**record, eligible=record["clean"] >= 409,
                             ms1=cost.get(method, {}).get(1, ""), ms10=cost.get(method, {}).get(10, "")))
    tags, columns = [], []
    for method, ref in run.compare(dev=True):
        for rt in ROUTES:
            a, b = [values[rt, m] for m in (method, ref)]
            for k in ("correct", "joint", "five", "rmse", "ssim", "stable_rmse", "dark_rmse",
                      "contrast_rmse", "output_grid", "high_output", "low_output"):
                if k not in a or k not in b:
                    continue
                change = a[k].astype(float)-b[k].astype(float)
                higher = -change if k.endswith("rmse") else change
                tags.append(dict(method=method, reference=ref, route=rt, metric=k, n=len(labels),
                                 better=int((higher > 0).sum()), worse=int((higher < 0).sum())))
                columns.append(change*100 if k in counts else change)
    tables.write(run.DEST/"overview.csv", overview)
    tables.write(run.DEST/"scores.csv", scores)
    tables.write(run.DEST/"paired.csv", tables.effects(tags, columns, tables.paired_weights(labels)))
    print("verified development methods", len(methods), "paired estimates", len(tags), flush=True)


if __name__ == "__main__":
    summary()
