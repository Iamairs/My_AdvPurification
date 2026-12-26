"""Report tradeoffs in the development split without loading any test predictions."""
import argparse
import hashlib
import json

import numpy as np

import alignment
import tables


def get(folder, ids, network):
    cfg = json.loads((folder/"protocol.json").read_text(encoding="utf-8-sig"))
    final = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    measures = (*tables.METRICS, "linf", "res_gap", "other_gap")
    queries, arrays = tables.collect(folder/"items.csv", ("res", "other"), n=413, metrics=measures)
    direct = {(v["route"], v["source"]): int(v["correct"]) for v in tables.read_rows(folder/"direct.csv")}
    if queries != ids or cfg["model"]["initial"] != network or cfg["model"]["step"] != 3000:
        raise ValueError("Mismatched development continuation")
    return cfg["method"], arrays, direct, final["mse"]


def include_mild(folder, own, ids, values):
    archive = tables.DOC/"signal_mild"/folder.parent.name
    cfg = json.loads((archive/"protocol.json").read_text(encoding="utf-8-sig"))
    info = json.loads((archive/"complete.json").read_text(encoding="utf-8-sig"))
    original = json.loads((folder/"protocol.json").read_text(encoding="utf-8-sig"))
    if (cfg["method"] != own or cfg["model"] != original["model"] or info["replayed"] != 3*len(ids)
            or info["items"] != hashlib.sha256((archive/"items.csv").read_bytes()).hexdigest()
            or info["original"] != hashlib.sha256((folder/"items.csv").read_bytes()).hexdigest()):
        raise ValueError("Earlier development panel differs")
    extra_ids, mild = tables.collect(archive/"items.csv", ("res", "other"), n=len(ids),
        metrics=(*tables.METRICS, "linf", "res_gap", "other_gap"))
    expected = {(rt, own+"_mild") for rt in ("clean", "pgd", "old")}
    if extra_ids != ids or set(mild) != expected or set(values) & expected:
        raise ValueError("Unpaired mild adjustment")
    values.update(mild)


def all_models(models, base, complete_grid=False):
    origin = tables.DOC/"joint"/base/"ema_6000.json"
    initial = json.loads(origin.read_text(encoding="utf-8-sig"))["parameters"]
    ids, foundation = tables.collect(tables.DOC/"foundation/items.csv", ("res", "other"), n=413,
                                     metrics=(*tables.METRICS, "linf", "res_gap", "other_gap"))
    rows = []
    arrays = {}
    y = np.array([label for sid, label in ids])
    for model in models:
        directory = "fidelity_val" if model.startswith("fidelity_") else "signal_val"
        folder = tables.DOC/directory/model/"3000"
        own, values, direct, epsilon = get(folder, ids, initial)
        if complete_grid and directory == "signal_val":
            include_mild(folder, own, ids, values)
        for (rt, method), output in values.items():
            raw = foundation[rt, "raw"]
            full, near = alignment.improved(raw, output)
            both = full & near
            src = "other" if rt == "old" else "res"
            correct = output[src] == y
            gain = correct & (raw[src] != y)
            loss = ~correct & (raw[src] == y)
            values_summary = {k: round(float(output[k].mean()), 6) for k in (*tables.METRICS, "linf")}
            rows.append(dict(model=model, method=method, native=own, route=rt, n=len(y),
                             correct=int(correct.sum()), gain=int(gain.sum()), loss=int(loss.sum()),
                             all_five=int(both.sum()), correct_five=int((both & correct).sum()),
                             fix_five=int((both & gain).sum()),
                             gap=round(output[src+"_gap"].mean(), 6),
                             early=direct[rt, "pair"], low=direct[rt, "low"],
                             **values_summary, epsilon=round(epsilon, 8)))
            arrays[model, method, rt] = output
            if method == own:
                arrays[model, "native", rt] = output
            if method == own+"_medium":
                arrays[model, "scaled", rt] = output
    return y, rows, arrays, foundation


def compare(models, data, foundation, y):
    weights = tables.paired_weights(y)
    tags, columns = [], []
    def add(m, k, base, cond):
        for rt in ("clean", "pgd", "old"):
            src = "other" if rt == "old" else "res"
            a = data[m, k, rt]
            b = data[base, cond, rt] if base != "shared" else foundation[rt, cond]
            raw = foundation[rt, "raw"]
            for field in ("accuracy", "benefit", "gap", "rmse", "stable_rmse", "dark_rmse", "contrast_rmse", "ssim"):
                if field in ("accuracy", "benefit"):
                    aa, bb = a[src] == y, b[src] == y
                    if field == "benefit":
                        ag, al = alignment.improved(raw, a)
                        bg, bl = alignment.improved(raw, b)
                        aa = aa & ag & al & (raw[src] != y)
                        bb = bb & bg & bl & (raw[src] != y)
                    delta = (aa*1.-bb*1.)*100
                else:
                    key = src+"_gap" if field == "gap" else field
                    delta = a[key]-b[key]
                direction = -delta if field.endswith("rmse") else delta
                tags.append(dict(route=rt, model=m, option=k, baseline=base, control=cond, metric=field,
                                 n=len(y), better=int((direction > 0).sum()), worse=int((direction < 0).sum())))
                columns.append(delta)
    for i, method in enumerate(models):
        for baseline in models[:i]:
            add(method, "native", baseline, "native")
            add(method, "scaled", baseline, "scaled")
        for source in ("single", "shuffle", "mean", "self", "off"):
            add(method, "pair", method, source)
        add(method, "native", "shared", "raw")
        add(method, "scaled", "shared", "raw")
        add(method, "scaled", "shared", "balanced")
    return [v for j in range(0, len(tags), 128)
            for v in tables.effects(tags[j:j+128], columns[j:j+128], weights)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("base")
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    y, scores, data, foundation = all_models(args.models, args.base, complete_grid=args.tag == "development")
    dest = tables.DOC/"fidelity_comparison"/args.tag
    tables.write(dest/"scores.csv", scores)
    tables.write(dest/"paired.csv", compare(args.models, data, foundation, y))
