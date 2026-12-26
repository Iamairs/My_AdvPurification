"""Separate changes to position consistency, accuracy and the error of the pair midpoint."""
import argparse

import numpy as np

import paired_position_table as placed
import tables


run, s = placed.run, placed.s
STATES = ("right", "wrong", "mixed", "none")


def characterize(labels, views, reader):
    """First position is the origin. Each other position forms one pair with that origin."""
    if len(views) != 4 or labels.ndim != 1 or views[0]["rms"].any():
        raise ValueError("Require one origin and three alternative positions")
    pred, err, diff = (np.stack([v[k] for v in views]) for k in (reader, "rmse", "rms"))
    if (pred.shape != (4, len(labels)) or err.shape != pred.shape or diff.shape != pred.shape
            or not np.isfinite([pred, err, diff]).all() or not np.isin(pred, np.arange(10)).all()
            or np.any(err < 0) or np.any(diff < 0)
            or np.any(diff > err+err[0]+1e-4) or np.any(diff < abs(err-err[0])-1e-4)):
        raise ValueError("Inconsistent distances or predictions")
    hit = pred == labels
    fixed = (pred == pred[0]).all(0)
    # Stable correct, stable wrong, sometimes correct, changing but always wrong.
    outcomes = dict(right=hit.all(0), wrong=fixed & ~hit[0], mixed=~fixed & hit.any(0), none=~fixed & ~hit.any(0))
    if not np.all(sum(x.astype(int) for x in outcomes.values()) == 1):
        raise ValueError("Position outcomes are not a partition")
    pair_mse = .5*(err[0]**2+(err[1:]**2).mean(0))
    spread = .25*(diff[1:]**2).mean(0)
    midpoint = pair_mse-spread
    if np.min(midpoint) < -1e-4:
        raise ValueError("Impossible midpoint error")
    return dict(**outcomes, fixed=fixed, origin=hit[0], pair_mse=pair_mse, spread=spread, midpoint=midpoint)


def factors():
    """Contrasts on the four equally trained models, averaging over both settings of the other factor."""
    u, a, t, b = [run.name(k) for k in ("uniform", "anchor", "symmetric", "combined")]
    return {"consistency": {t: .5, b: .5, u: -.5, a: -.5},
            "retain_origin": {a: .5, b: .5, u: -.5, t: -.5},
            "interaction": {b: 1., a: -1., t: -1., u: 1.}}


def summarize(kind):
    dest = run.DEST[kind]
    verified = s.read(dest/"verified.json")
    if (verified["kind"] != kind or verified["code"] != run.code()
            or verified["registered"] != s.sha(run.train.PLAN)
            or any(s.sha(dest/(name+".csv")) != sha for name, sha in verified["tables"].items())):
        raise ValueError("Missing or changed position results")
    if kind == "test":
        ids, _ = placed.cross.resolve(["foundation"])
    else:
        ids, _ = tables.collect(s.DOC/"foundation/items.csv", ("res", "other"), n=413)
    labels = np.asarray([y for _, y in ids])
    weights = tables.paired_weights(labels)
    ref = {(r["method"], r["route"]): r for r in tables.read_rows(dest/"overview.csv")}
    values, totals, tags, columns, transitions = {}, [], [], [], []
    for mode in ("low", run.train.CONTROL, *run.MODES):
        old = mode not in run.MODES
        name = run.ref.tag(mode) if old else run.name(mode)
        folder = run.ref.DEST/kind if old else dest
        if verified["outputs"][name] != s.sha(folder/name/"complete.json"):
            raise ValueError("Changed positional input")
        block = placed.old.inspect(kind, mode, ids) if old else placed.inspect(kind, mode, ids)
        for rt in run.ref.ROUTES[kind]:
            reader = "other" if rt == "old" or rt.startswith("mob") else "res"
            v = characterize(labels, [block[(rt, *p)] for p in run.OFFSETS], reader)
            x = ref[name, rt]
            if (int(x["n"]) != len(labels) or int(x["all_correct"]) != v["right"].sum()
                    or int(x["changed"]) != (~v["fixed"]).sum() or int(x["correct"]) != v["origin"].sum()
                    or int(x["any_correct"]) != (v["right"] | v["mixed"]).sum()):
                raise ValueError("Disagreement with position summary")
            values[name, rt] = v
            totals.append(dict(method=name, route=rt, n=len(labels),
                **{k: int(d.sum()) if d.dtype == bool else round(float(d.mean()), 8) for k, d in v.items()}))
    for rt in run.ref.ROUTES[kind]:
        for effect, terms in factors().items():
            for metric, sample in values[run.CONTROL, rt].items():
                d = sum(w*values[m, rt][metric] for m, w in terms.items())
                unit = "pp" if sample.dtype == bool else "gray_squared"
                tags.append(dict(route=rt, effect=effect, metric=metric, unit=unit, n=len(labels)))
                columns.append(d*100 if unit == "pp" else d)
        for a, b in run.pairs():
            first, second = values[a, rt], values[b, rt]
            flow = {u+"_to_"+w: int((second[u] & first[w]).sum()) for u in STATES for w in STATES}
            if sum(flow.values()) != len(labels):
                raise ValueError("Lost paired outcomes")
            transitions.append(dict(route=rt, method=a, baseline=b, n=len(labels), **flow))
    results = dict(stability=totals, factors=tables.effects(tags, columns, weights), transitions=transitions)
    for k, rows in results.items():
        tables.write(dest/(k+".csv"), rows)
    print("verified stability", kind, {k: len(v) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["val", "test"])
    summarize(p.parse_args().split)
