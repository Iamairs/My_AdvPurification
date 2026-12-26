"""Paired image and semantic changes following a reversible spatial intervention."""
import argparse
from collections import defaultdict

import numpy as np

import alignment
import cross_reader as cross
import study as s
import tables
import translation_eval as run


def inspect(kind, mode, ids):
    name = run.tag(mode)
    dest = run.DEST/kind/name
    meta, done = [s.read(dest/(k+".json")) for k in ("protocol", "complete")]
    if (meta["kind"] != kind or meta["method"] != name or meta["code"] != run.code()
            or meta["plan"] != s.sha(run.train.PLAN) or done["protocol"] != s.json_hash(meta)
            or done["count"] != len(ids)*len(run.ROUTES[kind])*len(run.OFFSETS[kind])
            or done["hashes"] != {k: s.sha(dest/(k+".csv")) for k in
                                 (("items", "phases") if meta["phase"] else ("items",))}):
        raise ValueError("Unexpected translation archive")
    rows = tables.read_rows(dest/"items.csv")
    grouped = defaultdict(list)
    for r in rows:
        if r["method"] != name:
            raise ValueError("Unexpected model")
        grouped[r["route"], int(r["dy"]), int(r["dx"])].append(r)
    if set(grouped) != {(rt, *off) for rt in run.ROUTES[kind] for off in run.OFFSETS[kind]}:
        raise ValueError("Changed offsets")
    data = {}
    for key, block in grouped.items():
        if [(r["sample"], int(r["label"])) for r in block] != ids:
            raise ValueError("Different query set or order")
        metrics = (*tables.METRICS, "res", "other", "semantic", "feature", "rms", "maximum", "linf")
        value = {k: np.asarray([float(r[k]) for r in block]) for k in metrics}
        if (not all(np.isfinite(v).all() for v in value.values()) or max(value["linf"]) > 8.001
                or key[1:] == (0, 0) and (value["rms"].any() or value["feature"].any())):
            raise ValueError("Invalid origin, measurement or bound")
        data[key] = value
    return data


def summarize(kind):
    dest = run.DEST/kind
    if kind == "test":
        ids, original = cross.resolve(["foundation", "iso_low", run.tag("equivariant")])
        modes = run.TEST
    else:
        ids, original = tables.collect(tables.DOC/"foundation/items.csv", ("res", "other"), n=413)
        modes = run.MODES
    y = np.array([label for _, label in ids])
    weights = tables.paired_weights(y)
    rows, tags, columns, store = [], [], [], {}
    for mode in modes:
        output = inspect(kind, mode, ids)
        name = run.tag(mode)
        for (rt, dy, dx), value in output.items():
            zero = output[rt, 0, 0]
            key = "other" if rt == "old" or rt.startswith("mob") else "res"
            source = "mob" if rt.startswith("mob") else key
            if kind == "test":
                registered = original[rt, name]
                if (not np.array_equal(zero[key], registered[source])
                        or any(not np.array_equal(zero[k], registered[k]) for k in tables.METRICS)):
                    raise ValueError("Origin does not reproduce the frozen scores")
            raw = original[rt, "raw"]
            correct = value[key] == y
            gained = (raw[source] != y) & correct
            full, local = alignment.improved(raw, value)
            strict = gained & full & local
            semantic = value["semantic"] == y
            origin = zero[key] == y
            switched = value[key] != zero[key]
            diff = (correct*1.-origin)*100
            shared = dict(split=kind, method=name, route=rt, reader=source, dy=dy, dx=dx, n=len(y))
            rows.append(dict(**shared, correct=int(correct.sum()), gained=int(gained.sum()),
                             lost=int(((raw[source] == y) & ~correct).sum()),
                             correct_pct=round(float(correct.mean()*100), 6), drop_pp=round(float(-diff.mean()), 6),
                             switched=int(switched.sum()), rescued=int((~origin & correct).sum()),
                             damaged=int((origin & ~correct).sum()), semantic=int(semantic.sum()),
                             semantic_switch=int((value["semantic"] != zero["semantic"]).sum()),
                             five=int((full & local).sum()), joint=int(strict.sum()),
                             max_pixel_delta=round(float(value["maximum"].max()), 7),
                             p95_rms=round(float(np.quantile(value["rms"], .95)), 7),
                             **{k: round(float(value[k].mean()), 8) for k in
                                ("rms", "feature", "rmse", "ssim", "stable_rmse", "displacement")}))
            store[rt, name, dy, dx] = dict(correct=correct*100., semantic=semantic*100.,
                    flip=switched*100., joint=strict*100., five=(full & local)*100.,
                    rms=value["rms"], rmse=value["rmse"], stable_rmse=value["stable_rmse"])
    for (rt, name, dy, dx), output in store.items():
        refs = []
        if (dy, dx) != (0, 0):
            refs.append(("origin", name, 0, 0))
        if name != "iso_low":
            refs.append(("low", "iso_low", dy, dx))
        if name == "shift_equivariant" and kind == "val":
            refs.extend([("component", x, dy, dx) for x in ("shift_circular", "shift_shifted")])
        for compare, target, cy, cx in refs:
            for k, values in output.items():
                ref = store[rt, target, cy, cx][k]
                tags.append(dict(split=kind, method=name, route=rt, dy=dy, dx=dx, n=len(y),
                                 comparison=compare, baseline=target, by=cy, bx=cx, metric=k))
                columns.append(values-ref)
    result = []
    for j in range(0, len(tags), 100):
        result.extend(tables.effects(tags[j:j+100], columns[j:j+100], weights))
    tables.write(dest/"scores.csv", rows)
    tables.write(dest/"paired.csv", result)
    s.paths.write_once(dest/"verified.json", dict(split=kind, n=len(ids), conditions=len(rows),
                       paired=len(result), analysis=s.sha(__file__),
                       models={run.tag(k): s.sha(dest/run.tag(k)/"complete.json") for k in modes},
                       records={k: s.sha(dest/(k+".csv")) for k in ("scores", "paired")}))
    print("verified", kind, len(rows), len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["val", "test"])
    summarize(p.parse_args().split)
