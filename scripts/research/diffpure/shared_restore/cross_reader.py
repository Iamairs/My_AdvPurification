"""Cross-reader accounting. All comparisons are paired by query, including the across-reader average."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import tables
import alignment

NAMES = ("res", "mob", "vit", "swin", "vgg")
OTHERS = NAMES[1:]
FRESH = NAMES[2:]
ATTACKS = ("pgd", "autoattack")
ROUTES = ("clean", *(m+"8_"+a for m in NAMES for a in ATTACKS))
EXTRA = ("linf", *(n+"_"+k for n in NAMES for k in ("gap", "cos", "lead", "rank")))
MEASURES = (*tables.METRICS, *EXTRA)
DEST = tables.DOC/"cross_reader"


def get(group):
    folder = tables.DOC/"benchmark"/group
    meta = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    blocks, ids = {}, None
    for rt in meta["routes"]:
        path = folder/(rt+".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["hashes"][rt]:
            raise ValueError(f"Different table for {rt}")
        current, values = tables.collect(path, NAMES, metrics=MEASURES)
        if ids is None:
            ids = current
        if ids != current or {key for key in values} != {(rt, m) for m in meta["methods"]}:
            raise ValueError("Queries not in the same order")
        blocks.update(values)
    return ids, blocks


def resolve(groups):
    ids, values = None, {}
    for group in groups:
        current, blocks = get(group)
        if ids is None:
            ids = current
        if current != ids:
            raise ValueError("Unpaired benchmark tables")
        for key in values.keys() & blocks.keys():
            if any(not np.array_equal(v, blocks[key][k]) for k, v in values[key].items()):
                raise ValueError("Duplicate method produced different results")
        values.update(blocks)
    return ids, values


def primary(tag, block, y):
    metrics = {k: round(float(block[k].mean()), 7) for k in (*tables.METRICS, "linf")}
    result = []
    for name in NAMES:
        correct = block[name] == y
        rank = block[name+"_rank"]
        if not (np.all(rank >= 1) and np.all(rank <= len(y))):
            raise ValueError("Bad retrieval rank")
        vals = dict(reader=name, correct=int(correct.sum()), pct=round(100*float(correct.mean()), 5),
                    gap=round(float(block[name+"_gap"].mean()), 6),
                    cosine=round(float(block[name+"_cos"].mean()), 7), top1=int((rank == 1).sum()),
                    top5=int((rank <= 5).sum()), mean_rr=round(float((1/rank).mean()), 6),
                    median_rank=float(np.median(rank)), lead=round(float(block[name+"_lead"].mean()), 7))
        result.append(dict(**tag, **vals))
    return dict(**tag, **metrics), result


def joint_metrics(tag, output, raw, y):
    global_, near = alignment.improved(raw, output)
    both = global_ & near
    corrected = {n: (output[n] == y) & (raw[n] != y) for n in NAMES}
    valid = {n: (output[n] == y) & (output[n+"_cos"] > raw[n+"_cos"]) for n in NAMES}
    accurate = sum(output[n] == y for n in OTHERS)
    fixes = sum(corrected[n] for n in OTHERS)
    improvements = sum(output[n+"_cos"] > raw[n+"_cos"] for n in OTHERS)
    paired = sum(valid[n] for n in OTHERS)
    rank = sum(output[n+"_rank"] < raw[n+"_rank"] for n in OTHERS)
    source = tag["route"].split("8_")[0]
    return dict(**tag, global_better=int(global_.sum()), local_better=int(near.sum()),
                all_five=int(both.sum()), source_fixes_with_five=int((both & corrected[source]).sum()),
                external_3_right=int((accurate >= 3).sum()), external_2_fixes=int((fixes >= 2).sum()),
                external_2_fixes_with_five=int(((fixes >= 2) & both).sum()),
                external_3_closer=int((improvements >= 3).sum()),
                external_3_right_with_five=int((both & (accurate >= 3)).sum()),
                external_3_right_and_closer_with_five=int(((paired >= 3) & both).sum()),
                external_3_better_rank_with_five=int((both & (rank >= 3)).sum()),
                external_all_right_with_five=int((both & (accurate == len(OTHERS))).sum()))


def subset_scores(ids, blocks):
    rows = tables.read_rows(tables.DOC/"acquisition/grids.csv")
    raw = {r["sample"]: r["grid"] for r in rows if r["split"] == "test"}
    label = np.array([y for _, y in ids])
    subset = np.array([raw[sid] == "128x128" for sid, _ in ids])
    if subset.sum() != 782 or set(label[subset]) != {1, 3, 4, 7}:
        raise ValueError("Incorrect equal-grid cohort")
    output = []
    for (rt, method), vals in blocks.items():
        for key, mask in (("128", subset), ("others", ~subset)):
            result = {k: int((vals[k][mask] == label[mask]).sum()) for k in NAMES}
            output.append(dict(route=rt, method=method, grid=key, n=int(mask.sum()), **result,
                               rmse=round(float(vals["rmse"][mask].mean()), 5),
                               ssim=round(float(vals["ssim"][mask].mean()), 6),
                               stable_rmse=round(float(vals["stable_rmse"][mask].mean()), 5)))
    return output


def gap(a, b, name, y):
    return ((a[name] == y).astype(float)-(b[name] == y).astype(float))*100


def contrasts(values, y, pairs, weights):
    descriptions, columns = [], []
    def add(rt, name, baseline, metric, vector, lower=False):
        diff = -vector if lower else vector
        descriptions.append(dict(route=rt, method=name, baseline=baseline, metric=metric, n=len(y),
                                 better=int((diff > 0).sum()), worse=int((diff < 0).sum())))
        columns.append(vector)
    for name, old in pairs:
        for rt in ROUTES:
            if (rt, name) not in values or (rt, old) not in values:
                continue
            a, b = [values[rt, m] for m in (name, old)]
            readers = NAMES if rt == "clean" or rt.startswith("res8_") else ("res", rt.split("8_")[0])
            for n in readers:
                add(rt, name, old, n, gap(a, b, n, y))
                add(rt, name, old, n+"_cos", a[n+"_cos"]-b[n+"_cos"])
                add(rt, name, old, n+"_top1", ((a[n+"_rank"] == 1)*1.-(b[n+"_rank"] == 1)*1.)*100)
            for k in tables.PRIMARY:
                add(rt, name, old, k, a[k]-b[k], k.endswith("rmse"))
            if rt.startswith("res8_") or rt == "clean":
                add(rt, name, old, "external_same_input", np.mean([gap(a, b, n, y) for n in OTHERS], axis=0))
        for atk in ATTACKS:
            for tag, readers in (("external_own", OTHERS), ("fresh_own", FRESH)):
                routes = [(n+"8_"+atk, n) for n in readers]
                if not all((rt, m) in values for rt, n in routes for m in (name, old)):
                    continue
                groups = [(values[rt, name], values[rt, old], n) for rt, n in routes]
                add(atk, name, old, tag, np.mean([gap(a, b, n, y) for a, b, n in groups], axis=0))
                for k in ("rmse", "ssim", "stable_rmse"):
                    change = np.mean([a[k]-b[k] for a, b, _ in groups], axis=0)
                    add(atk, name, old, tag+"_"+k, change, k != "ssim")
        while len(columns) >= 128:
            yield from tables.effects(descriptions[:128], columns[:128], weights)
            del descriptions[:128], columns[:128]
    if columns:
        yield from tables.effects(descriptions, columns, weights)


def combined(values, y):
    summary = []
    methods = sorted({m for _, m in values})
    for m in methods:
        for route in ("clean", *ATTACKS):
            for source in ("same", "own"):
                if source == "own" and route == "clean":
                    continue
                data = []
                for n in NAMES:
                    rt = "clean" if route == "clean" else ("res" if source == "same" else n)+"8_"+route
                    if (rt, m) not in values:
                        break
                    data.append(values[rt, m])
                if len(data) != len(NAMES):
                    continue
                counts = {n: int((v[n] == y).sum()) for n, v in zip(NAMES, data)}
                stats = {n: round(100*v/len(y), 5) for n, v in counts.items()}
                means = {k: round(float(np.mean([d[k].mean() for d in data[1:]])), 6) for k in tables.PRIMARY}
                summary.append(dict(source=source, route=route, method=m, n=len(y), **stats,
                                    external=round(100*sum(counts[k] for k in OTHERS)/len(OTHERS)/len(y), 6),
                                    fresh=round(100*sum(counts[k] for k in FRESH)/len(FRESH)/len(y), 6), **means))
    return summary


def summarize(ids, values, pairs, dest):
    y = np.array([label for _, label in ids])
    methods = set(m for _, m in values)
    if not all(a in methods and b in methods and a != b for a, b in pairs):
        raise ValueError("Unknown comparison")
    fidelity, scores, both, edits = [], [], [], []
    for (rt, m), v in values.items():
        tag = dict(route=rt, method=m, n=len(y))
        measures, stats = primary(tag, v, y)
        fidelity.append(measures)
        scores.extend(stats)
        if rt != "clean" and m != "raw":
            raw = values[rt, "raw"]
            both.append(joint_metrics(tag, v, raw, y))
            edits.append(dict(route=rt, method=m, **alignment.summary(raw, v, NAMES, y)))
    weights = tables.paired_weights(y)
    reports = dict(fidelity=fidelity, scores=scores, simultaneous=both, alignment=edits,
                   by_grid=subset_scores(ids, values), overview=combined(values, y),
                   paired=list(contrasts(values, y, pairs, weights)))
    for k, rows in reports.items():
        if rows:
            tables.write(dest/(k+".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    file = args.plan if args.plan.is_absolute() else tables.DOC.parents[4]/args.plan
    plan = json.loads(file.read_text(encoding="utf-8-sig"))
    summarize(*resolve(plan["groups"]), plan["comparisons"], DEST/plan["tag"])
