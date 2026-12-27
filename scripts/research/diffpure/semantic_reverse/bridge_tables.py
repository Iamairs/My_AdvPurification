"""Reproduce the paired pilot analysis from the tracked UTF-8 tables. No models or images needed."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import summarize as pilot

ROOT = pilot.DOC/"pilot"
OUT = ROOT/"tables"
N = 413
ROUTES = ("clean", "pgd", "old")
READERS = ("res", "other", "mob")
MAIN = ("base", "B", "C", "D", "E")
SWAPS = ("off", "first", "constant", "within", "between", "single", "double")
METRICS = (*pilot.KEYS, "displacement", "bright_iou", "edge_cos", "low_rmse", "detail_rmse",
           "b2", "h2", "interaction", "h_rms", "projection", "h_perp", "h_low", "h_detail")


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_table(name):
    folder = ROOT/"scores"
    info = load_json(folder/"complete.json")
    part = info["tables"][name]
    file = folder/(name+".csv")
    if (digest(load_json(folder/"protocol.json")) != info["protocol"]
            or sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != part["sha"]):
        raise ValueError(f"{name} does not match the recorded scoring manifest")
    with file.open(encoding="utf-8-sig", newline="") as stream:
        values = list(csv.DictReader(stream))
    if len(values) != part["n"]:
        raise ValueError(name)
    return values


def write(key, records):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/(key+".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def group(data, keys, ids, y):
    parts = defaultdict(list)
    for row in data:
        parts[tuple(row[k] for k in keys)].append(row)
    result = {}
    for key, part in parts.items():
        if ids != [v["sample"] for v in part] or not np.array_equal(y, [int(v["label"]) for v in part]):
            raise ValueError(f"Unpaired chips or labels at {key}")
        columns = {k: np.array([float(v[k]) for v in part]) for k in part[0] if k not in (*keys, "sample", "label")}
        if not np.isfinite(np.stack(list(columns.values()))).all():
            raise ValueError(f"Nonfinite {key}")
        result[key] = columns
    return result


def paired_input():
    refs = read_table("references")
    clean = [v for v in refs if v["route"] == "clean"]
    ids, y = [v["sample"] for v in clean], np.array([int(v["label"]) for v in clean])
    if len(ids) != N or len(set(ids)) != N or not all(i.startswith("val/") for i in ids):
        raise ValueError("Invalid development set")
    key = ("route", "method")
    refs = {rt: val for (rt, _), val in group(refs, key, ids, y).items()}
    cases = group(read_table("items"), key, ids, y)
    paths = group(read_table("paths"), (*key, "step"), ids, y)
    methods = ["raw", "ddim", "legacy", "fresh"]+[m+suffix for m in MAIN+SWAPS for suffix in ("", "_fit")]
    if (set(cases) != {(rt, m) for rt in ROUTES for m in methods} or set(refs) != set(ROUTES)
            or set(paths) != {(rt, m, str(k)) for rt in ROUTES for m in MAIN[1:] for k in (1, 5, 10, 15, 20)}):
        raise ValueError("Incomplete intervention matrix")
    return ids, y, cases, refs, paths, methods


def verify(ids, y, data, refs):
    scoring = load_json(ROOT/"scores/protocol.json")
    for g, sig in scoring["groups"].items():
        complete = load_json(ROOT/"generated"/g/"complete.json")
        cfg = load_json(ROOT/"generated"/g/"protocol.json")
        if (digest(complete) != sig or digest(cfg) != complete["protocol"] or cfg["validation"]["samples"] != digest(ids)
                or cfg["validation"]["labels"] != digest(y.tolist())):
            raise ValueError("Inconsistent generation records")
    for (rt, m), v in data.items():
        np.testing.assert_allclose(v["rmse"]**2, v["b2"]+v["h2"]+v["interaction"], rtol=2e-6, atol=1e-5)
        np.testing.assert_allclose(v["h_rms"]**2, v["h2"], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(v["b2"], data["clean", m]["rmse"]**2, rtol=2e-6, atol=1e-5)
        np.testing.assert_array_equal(v["changed"], data[rt, "raw"]["rmse"] > 0)
        for reader in READERS:
            if not ((v[reader] >= 0) & (v[reader] < 10) & (v[reader] == v[reader].astype(int))).all():
                raise ValueError("Invalid prediction")
            np.testing.assert_array_equal(v[reader] == y, v[reader+"_gap"] > 0)
    # Independent prior runs have different batch positions on the 100-chip subset.
    previous = {"endpoint": {"raw": "raw", "ddim": "ddim", "own": "legacy"},
                "reverse_180": {"ddim_pair": "fresh"}, "noise": {"anti_20": "base", "anti_20_pair": "base_fit"}}
    idx = {v: i for i, v in enumerate(ids)}
    audit = []
    for stem, mapping in previous.items():
        old = defaultdict(list)
        for r in pilot.rows(stem+"/items"):
            if r["method"] in mapping:
                old[r["route"], r["method"]].append(r)
        for rt in ROUTES:
            for name, here in mapping.items():
                rows = old[rt, name]
                ix = np.array([idx[q["sample"]] for q in rows])
                if len(set(ix.tolist())) != (100 if stem == "noise" else N):
                    raise ValueError("Missing or repeated original cases")
                np.testing.assert_array_equal(y[ix], [int(q["label"]) for q in rows])
                v = data[rt, here]
                for col in ("res", "other"):
                    np.testing.assert_array_equal(v[col][ix], [int(q[col]) for q in rows])
                errors = [abs(v[k][ix]-[float(q[k]) for q in rows]).max() for k in pilot.KEYS]
                if max(errors) > (5e-4 if stem == "noise" else 1e-5):
                    raise ValueError(f"{stem} {rt} {name} has changed by {max(errors)}")
                ref = refs[rt]["legacy" if stem == "endpoint" else "own"][ix]
                np.testing.assert_array_equal(ref, [int(q["predicted"]) for q in rows])
                audit.append(dict(source=stem, route=rt, previous=name, current=here, n=len(ix),
                                  changed_prediction=0, changed_reference=0, max_metric_diff=round(max(errors), 10)))
    write("replication", audit)


def n(mask):
    return int(mask.sum())


def avg(x):
    return round(float(x.mean()), 8)


def measures(y, clean, before, image):
    better = {k: image[k] > before[k] if k == "ssim" else image[k] < before[k] for k in pilot.KEYS}
    five = np.logical_and.reduce(list(better.values()))
    out = dict(five=five, **{"improved_"+k: v for k, v in better.items()})
    for r in READERS:
        damaged = (clean[r] == y) & (before["changed"] == 1) & (before[r] != y)
        hit = image[r] == y
        closer = image[r+"_cos"] > before[r+"_cos"]
        out[r] = dict(hit=hit, damaged=damaged, gained=hit & (before[r] != y), lost=~hit & (before[r] == y),
                      repaired=damaged & hit, closer=closer, repaired_five=damaged & hit & five,
                      strict=damaged & hit & five & closer)
    for readers, tag in ((READERS, "any2"), (READERS[1:], "ext2"), (READERS[:2], "both_res")):
        for field in ("damaged", "repaired", "strict"):
            out[tag+"_"+field] = np.stack([out[r][field] for r in readers]).sum(0) >= 2
    return out


def describe(y, data, refs, methods):
    stats = {}
    summary, reads, joint, failures = [], [], [], []
    for rt in ROUTES:
        observed = data[rt, "raw"]
        for m in methods:
            a = data[rt, m]
            z = stats[rt, m] = measures(y, data["clean", "raw"], observed, a)
            key = dict(route=rt, method=m, n=len(y))
            summary.append(dict(**key, **{r: n(z[r]["hit"]) for r in READERS}, changed=n(a["changed"]),
                                **{k: avg(a[k]) for k in METRICS}))
            joint.append(dict(**key, **{k: n(v) for k, v in z.items() if k not in READERS}))
            for r in READERS:
                reads.append(dict(**key, reader=r, **{k: n(v) for k, v in z[r].items()},
                                  gap=avg(a[r+"_gap"]), cosine=avg(a[r+"_cos"])))
                # Use matched weights with no semantic hint as the switch control.
                if m not in ("C", "C_fit", "legacy", "fresh", "base_fit"):
                    continue
                anchor = {"C": "off", "C_fit": "off_fit", "legacy": "ddim", "fresh": "ddim", "base_fit": "base"}[m]
                ref = refs[rt]["legacy" if m == "legacy" else "own"]
                wrong = ref != y
                base_ok, hit = data[rt, anchor][r] == y, a[r] == y
                failures.append(dict(**key, reader=r, control=anchor, reference_hit=n(~wrong), wrong=n(wrong),
                                     kept=n(wrong & base_ok & hit), spoiled=n(wrong & base_ok & ~hit),
                                     fixed=n(wrong & ~base_ok & hit), still_wrong=n(wrong & ~base_ok & ~hit),
                                     followed=n(wrong & (a[r] == ref)), newly_followed=n(wrong & (a[r] == ref)
                                                                                         & (data[rt, anchor][r] != ref)),
                                     good_ref_hit=n(~wrong & hit)))
    write("summary", summary)
    write("readers", reads)
    write("joint", joint)
    write("reference_errors", failures)
    return stats


def trajectory_table(paths):
    table = []
    for (rt, m, step), values in paths.items():
        table.append(dict(route=rt, method=m, step=int(step), n=N, **{k: avg(v) for k, v in values.items()}))
    write("trajectory", table)


def compare(y, data, stats):
    """Chip-paired percentage-point and original-unit differences using exactly the prior bootstrap."""
    draws = pilot.bootstrap(y)
    weights = np.stack([np.bincount(ix, minlength=len(y)) for ix in draws]).astype(np.float64)/len(y)
    contrasts = [(m, "raw") for m in ("base", "B", "C", "C_fit", "legacy", "fresh")]
    for suff in ("", "_fit"):
        contrasts.extend([("B"+suff, "base"+suff), ("C"+suff, "legacy"), ("C"+suff, "fresh")])
        contrasts.extend(("C"+suff, q+suff) for q in ("base", "B", "D", "E", *SWAPS))
    contrasts.extend((m+"_fit", m) for m in MAIN)
    p = []
    for rt in ROUTES:
        delta, names = [], []
        for new, old in contrasts:
            def add(metric, a, b, scale=1):
                v = scale*(a.astype(float)-b.astype(float))
                delta.append(v)
                names.append(dict(route=rt, method=new, baseline=old, metric=metric, n=len(v),
                                  more=n(v > 0), less=n(v < 0)))
            cur, base = data[rt, new], data[rt, old]
            u, v = stats[rt, new], stats[rt, old]
            for k in (*pilot.KEYS, "displacement", "h_rms", "projection"):
                add(k, cur[k], base[k])
            for k in ("five", "any2_strict", "ext2_strict", "both_res_strict"):
                add(k, u[k], v[k], 100)
            for r in READERS:
                for k in ("hit", "strict", "lost"):
                    add(r+"_"+k, u[r][k], v[r][k], 100)
                for k in ("gap", "cos"):
                    add(r+"_"+k, cur[r+"_"+k], base[r+"_"+k])
        matrix = np.stack(delta).T
        for start in range(0, len(names), 100):
            block = matrix[:, start:start+100]
            bounds = np.quantile(weights @ block, [.025, .975], axis=0)
            for i, d in enumerate(block.T):
                p.append(dict(**names[start+i], delta=avg(d), low=round(float(bounds[0, i]), 8),
                              high=round(float(bounds[1, i]), 8)))
    write("paired", p)


def reference_pairs(y, refs, data, stats):
    result = []
    for rt in ROUTES:
        ref = refs[rt]
        for kind in ("within", "between"):
            ix = ref[kind+"_donor"].astype(int)
            np.testing.assert_array_equal(np.sort(ix), np.arange(len(ix)))
            np.testing.assert_array_equal(ref[kind], ref["own"][ix])
            if (ix == np.arange(len(ix))).any() or not ((y[ix] == y) == (kind == "within")).all():
                raise ValueError("Swap labels or donors invalid")
            common = (ref["own"] == y) & (ref[kind] == y[ix])
            draws = pilot.bootstrap(y[common])
            for suffix in ("", "_fit"):
                a, b = "C"+suffix, kind+suffix
                for r in READERS:
                    first, alt = data[rt, a], data[rt, b]
                    u, v = stats[rt, a][r], stats[rt, b][r]
                    hit, swap_hit = u["hit"][common], v["hit"][common]
                    diff = 100*(hit.astype(float)-swap_hit.astype(float))
                    result.append(dict(route=rt, method=a, baseline=b, reader=r, n=n(common),
                                       own=n(hit), swapped=n(swap_hit), rescued=n(hit & ~swap_hit),
                                       lost=n(~hit & swap_hit), own_strict=n(u["strict"][common]),
                                       swapped_strict=n(v["strict"][common]),
                                       changed_pred=n(common & (first[r] != alt[r])),
                                       swapped_donor_label=n(common & (alt[r] == y[ix])),
                                       gap_delta=avg((first[r+"_gap"]-alt[r+"_gap"])[common]),
                                       rmse_delta=avg((first["rmse"]-alt["rmse"])[common]),
                                       **pilot.interval(diff, draws)))
    write("swaps", result)


def report(y, data, refs, stats, methods):
    for rt, r in (("clean", "res"), ("pgd", "res"), ("old", "other")):
        print(rt, "reference", n(refs[rt]["own"] == y), "legacy", n(refs[rt]["legacy"] == y))
        for m in methods:
            v, z = data[rt, m], stats[rt, m]
            print(rt, m, *(n(z[k]["hit"]) for k in READERS),
                  *(round(avg(v[k]), 4) for k in ("rmse", "ssim", "h_rms", "projection", r+"_gap")),
                  n(z["five"]), n(z[r]["strict"]), n(z["ext2_strict"]))


def main():
    ids, y, data, refs, paths, methods = paired_input()
    verify(ids, y, data, refs)
    stats = describe(y, data, refs, methods)
    trajectory_table(paths)
    compare(y, data, stats)
    reference_pairs(y, refs, data, stats)
    report(y, data, refs, stats, methods)


if __name__ == "__main__":
    main()
