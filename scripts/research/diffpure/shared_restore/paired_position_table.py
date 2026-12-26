"""Apply the registered per-image across-position criterion. Reuse original translation controls verbatim."""
import argparse
from collections import defaultdict

import numpy as np

import alignment
import cross_reader as cross
import paired_position_eval as run
import position_joint
import study as s
import tables
import translation_table as old


def exposure(y, clean, raw, outputs, reader, kind):
    """For development the eligibility criterion is a wrong input. Test additionally requires a correct clean image."""
    if kind == "test":
        return position_joint.events(y, reader, clean, raw, outputs, run.OFFSETS)
    left = outputs[0, 0]
    values = [outputs[k] for k in run.OFFSETS]
    preds = np.stack([z[reader] for z in values])
    semantic = np.stack([z["semantic"] for z in values])
    right = preds == y
    before = raw[reader] == y
    five = np.stack([np.logical_and(*alignment.improved(raw, z)) for z in values])
    moved = np.stack([z["rms"] for z in values[1:]])
    return dict(correct=right[0], all_correct=right.all(0), any_correct=right.any(0),
                changed=(preds != preds[0]).any(0), lost_some=right[0] & ~right.all(0),
                semantic=(left["semantic"] == y), all_semantic=(semantic == y).all(0),
                semantic_changed=(semantic != semantic[0]).any(0), five=five[0], all_five=five.all(0),
                wrong_input=~before, repaired=~before & right[0], all_repaired=~before & right.all(0),
                joint=~before & right[0] & five[0], all_joint=~before & (right & five).all(0),
                average_delta=moved.mean(0), worst_delta=moved.max(0))


def inspect(kind, mode, ids):
    key, n = run.name(mode), len(ids)
    folder = run.DEST[kind]/key
    meta, done = [s.read(folder/(k+".json")) for k in ("protocol", "complete")]
    routes = run.ref.ROUTES[kind]
    if (meta["kind"] != kind or meta["method"] != key or meta["plan"] != s.sha(run.train.PLAN)
            or meta["weights"] != run.training(mode)[0] or meta["code"] != run.code()
            or done["protocol"] != s.json_hash(meta) or meta["n"] != n or meta["routes"] != list(routes)
            or meta["offsets"] != [list(p) for p in run.OFFSETS] or done["items"] != s.sha(folder/"items.csv")
            or done["count"] != n*len(routes)*len(run.OFFSETS)):
        raise ValueError(f"Unverified position archive {mode}")
    grouped = defaultdict(list)
    for r in tables.read_rows(folder/"items.csv"):
        if r["method"] != key:
            raise ValueError("Unexpected method")
        grouped[r["route"], int(r["dy"]), int(r["dx"])].append(r)
    if set(grouped) != {(rt, *off) for rt in routes for off in run.OFFSETS}:
        raise ValueError("Incomplete positions")
    values = {}
    for location, block in grouped.items():
        if [(r["sample"], int(r["label"])) for r in block] != ids:
            raise ValueError("Mismatched paired sample")
        stats = (*tables.METRICS, "res", "other", "semantic", "feature", "rms", "maximum", "linf")
        value = {k: np.array([float(r[k]) for r in block]) for k in stats}
        if (not all(np.isfinite(v).all() for v in value.values()) or max(value["linf"]) > 8.001
                or location[1:] == (0, 0) and (value["rms"].any() or value["feature"].any())):
            raise ValueError("Bad position measurements")
        values[location] = value
    return values


def rule(rows):
    by_key = {(r["method"], r["route"]): r for r in rows}
    def conditions(method):
        return dict(clean=int(by_key[method, "clean"]["correct"]),
                    correct=int(by_key[method, "pgd"]["correct"]),
                    joint=min(int(by_key[method, rt]["all_joint"]) for rt in ("pgd", "old")))
    baseline = conditions(run.CONTROL)
    result = []
    for m in run.MODES:
        key = run.name(m)
        observed = conditions(key)
        ok = (observed["clean"] >= 409 and observed["correct"] > baseline["correct"]
              and observed["joint"] > baseline["joint"])
        result.append(dict(method=key, **observed, control_correct=baseline["correct"],
                           control_joint=baseline["joint"], eligible=ok))
    return result


def summarize(kind):
    dest = run.DEST[kind]
    if kind == "test":
        if run.plan() != s.read(run.REGISTERED):
            raise ValueError("Changed method panel")
        ids, original = cross.resolve(["foundation", "iso_low", run.CONTROL]+[run.name(m) for m in run.MODES])
    else:
        ids, original = tables.collect(s.DOC/"foundation/items.csv", ("res", "other"), n=413)
    y = np.array([label for _, label in ids])
    weights = tables.paired_weights(y)
    rows, detail, tags, columns = [], [], [], []
    stored, outputs = {}, {}
    histories = set()
    for mode in ("low", run.train.CONTROL, *run.MODES):
        if mode in run.MODES:
            key = run.name(mode)
            block = inspect(kind, mode, ids)
            histories.add(run.training(mode)[1])
            folder = dest
        else:
            key = run.ref.tag(mode)
            block = old.inspect(kind, mode, ids)
            folder = run.ref.DEST/kind
        outputs[key] = s.sha(folder/key/"complete.json")
        for rt in run.ref.ROUTES[kind]:
            raw = original[rt, "raw"]
            k = "other" if rt == "old" or rt.startswith("mob") else "res"
            reader = "mob" if rt.startswith("mob") else k
            views = {p: block[(rt, *p)] for p in run.OFFSETS}
            z = views[0, 0]
            if kind == "test":
                reference = original[rt, key]
                if (not np.array_equal(z[k], reference[reader])
                        or any(not np.array_equal(z[f], reference[f]) for f in tables.METRICS)):
                    raise ValueError("Different frozen predictions")
            values = exposure(y, original["clean", "raw"], raw, views, reader, kind)
            values.update(lost=(raw[reader] == y) & (z[k] != y), edit=z["displacement"], rmse=z["rmse"])
            stored[key, rt] = values
            common = dict(method=key, route=rt, reader=reader, n=len(y))
            rows.append(dict(**common, **{m: int(v.sum()) if v.dtype == bool else round(float(v.mean()), 8)
                                           for m, v in values.items()}))
            for shift, view in views.items():
                five = np.logical_and(*alignment.improved(raw, view))
                hits = view[k] == y
                detail.append(dict(**common, dy=shift[0], dx=shift[1],
                    correct=int(hits.sum()), gained=int((hits & (raw[reader] != y)).sum()),
                    semantic=int((view["semantic"] == y).sum()), five=int(five.sum()),
                    **{a: round(float(view[a].mean()), 8) for a in ("rms", "rmse", "ssim", "displacement")}))
    if len(histories) != 1:
        raise ValueError("Training draws differ")
    for rt in run.ref.ROUTES[kind]:
        for a, b in run.pairs():
            first, other = stored[a, rt], stored[b, rt]
            for k, v in first.items():
                change = v.astype(float)-other[k]
                if v.dtype == bool:
                    change *= 100
                tags.append(dict(route=rt, method=a, baseline=b, metric=k, n=len(y),
                        positive=int((change > 0).sum()), negative=int((change < 0).sum())))
                columns.append(change)
    contrasts = []
    for j in range(0, len(tags), 100):
        contrasts.extend(tables.effects(tags[j:j+100], columns[j:j+100], weights))
    records = dict(overview=rows, positions=detail, paired=contrasts)
    if kind == "val":
        records["criterion"] = rule(rows)
        print("observed", records["criterion"])
    files = {}
    for key, block in records.items():
        tables.write(dest/(key+".csv"), block)
        files[key] = s.sha(dest/(key+".csv"))
    info = dict(kind=kind, analysis=s.signatures(__file__, position_joint.__file__, old.__file__, alignment.__file__),
                code=run.code(), registered=s.sha(run.train.PLAN), outputs=outputs, tables=files, n=len(y),
                eligible=[r["method"] for r in records.get("criterion", []) if r["eligible"]])
    s.paths.write_once(dest/"verified.json", info)
    print("verified", kind, len(rows), len(detail), len(contrasts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("val", "test"))
    summarize(p.parse_args().step)
