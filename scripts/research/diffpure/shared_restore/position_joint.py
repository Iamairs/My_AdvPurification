"""Across all four positions, is the SAME example still correct and closer to its original?"""
import numpy as np

import alignment
import cross_reader
import study as s
import tables
import translation_table as t


def events(y, reader, clean, raw, outputs, offsets):
    if len(set(offsets)) != len(offsets) or offsets[0] != (0, 0) or len(offsets) < 2:
        raise ValueError("Require one origin and distinct nonzero shifts")
    source = "other" if reader == "mob" else reader
    zs = [outputs[k] for k in offsets]
    if any(v["rms"].shape != y.shape for v in zs) or zs[0]["rms"].any():
        raise ValueError("Incompatible shift results")
    preds = np.stack([z[source] for z in zs])
    semantic = np.stack([z["semantic"] for z in zs])
    right = preds == y
    damaged = (raw["rmse"] > 0) & (clean[reader] == y) & (raw[reader] != y)
    five = np.stack([np.logical_and(*alignment.improved(raw, z)) for z in zs])
    dx = np.stack([z["rms"] for z in zs[1:]])
    moved = np.stack([z["displacement"] for z in zs])
    # ||z_s - z_0|| <= ||z_s - x|| + ||z_0 - x||. Keep exact zeros well-defined.
    norm = moved[1:]+moved[0]
    ratio = np.divide(dx, norm, out=np.zeros_like(dx, dtype=float), where=norm > 0)
    if np.any(ratio > 1.0001) or np.any((norm == 0) & (dx > 0)):
        raise ValueError("Displacement inequality failed")
    return dict(correct=right[0], all_correct=right.all(0), any_correct=right.any(0),
                changed=(preds != preds[0]).any(0), lost_some=right[0] & ~right.all(0),
                semantic=(semantic[0] == y), all_semantic=(semantic == y).all(0),
                semantic_changed=(semantic != semantic[0]).any(0),
                five=five[0], all_five=five.all(0), damaged=damaged,
                repaired=damaged & right[0], all_repaired=damaged & right.all(0),
                joint=damaged & right[0] & five[0], all_joint=damaged & (right & five).all(0),
                average_delta=dx.mean(0), worst_delta=dx.max(0), relative_change=ratio.mean(0))


def main():
    run = t.run
    folder = run.DEST/"test"
    record = s.read(folder/"verified.json")
    if record["analysis"] != s.sha(t.__file__) or record["n"] != 2425:
        raise ValueError("Unmatched test statistics")
    ids, inputs = cross_reader.resolve(["foundation"])
    labels = np.asarray([v for _, v in ids])
    weights = tables.paired_weights(labels)
    shifts = run.OFFSETS["test"]
    methods = [run.tag(k) for k in run.TEST]
    results = {}
    totals, tags, columns = [], [], []
    for mode, name in zip(run.TEST, methods):
        if record["models"][name] != s.sha(folder/name/"complete.json"):
            raise ValueError("Changed position archive")
        data = t.inspect("test", mode, ids)
        for rt in run.ROUTES["test"]:
            key = "mob" if rt.startswith("mob") else "res"
            z = {p: data[(rt, *p)] for p in shifts}
            v = events(labels, key, inputs["clean", "raw"], inputs[rt, "raw"], z, shifts)
            totals.append(dict(method=name, route=rt, reader=key, n=len(labels),
                **{k: int(a.sum()) if a.dtype == bool else round(float(a.mean()), 8) for k, a in v.items()}))
            results[rt, name] = v
    for rt in run.ROUTES["test"]:
        b, a = [results[rt, name] for name in methods]
        for k, value in a.items():
            delta = value.astype(float) - b[k]
            if value.dtype == bool:
                delta *= 100
            tags.append(dict(route=rt, method=methods[1], baseline=methods[0], metric=k, n=len(labels),
                             positive=int((delta > 0).sum()), negative=int((delta < 0).sum())))
            columns.append(delta)
    contrasts = tables.effects(tags, columns, weights)
    tables.write(folder/"all_positions.csv", totals)
    tables.write(folder/"all_paired.csv", contrasts)
    print("verified positions", len(totals), len(contrasts))


if __name__ == "__main__":
    main()
