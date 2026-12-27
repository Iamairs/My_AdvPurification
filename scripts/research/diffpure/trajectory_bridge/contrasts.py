"""Paired, class-stratified uncertainty, exact denominators and historical audit."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

import pair_tables as pt

SEED, REPS = 28179, 5000
PRIMARY = ("clean", "res8_pgd", "res8_autoattack")
EXTERNAL = ("mob", "vit", "swin", "vgg")


def boot_counts(y, reps=REPS, seed=SEED):
    """Reuse the same within-class chip multiplicities across methods and readers."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((reps, len(y)), dtype=np.int16)
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        counts[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1./len(idx)), size=reps)
    if np.any(counts.sum(1) != len(y)):
        raise ValueError("Invalid resampling")
    return counts.astype(float)/len(y)


def paired(first, second, w, labels):
    delta = first.astype(np.float64)-second.astype(np.float64)
    if delta.ndim != 2 or delta.shape[0] != w.shape[1] or delta.shape[1] != len(labels):
        raise ValueError("Incompatible score matrix")
    estimate = np.mean(delta, axis=0)
    lo, hi = np.quantile(w@delta, [.025, .975], axis=0)
    return [dict(metric=k, delta=round(float(estimate[i]), 7),
                 low=round(float(lo[i]), 7), high=round(float(hi[i]), 7),
                 more=pt.yes(delta[:, i] > 0), less=pt.yes(delta[:, i] < 0))
            for i, k in enumerate(labels)]


def columns(data, anchor, reader):
    m = pt.measures(data, anchor)
    return {"hit_pp": 100.*m[reader]["hit"], "strict_pp": 100.*m[reader]["strict"],
            "five_pp": 100.*m["five"], "external_strict_pp": 100.*m["ext2_strict"],
            "ref_hit_pp": 100.*(data["ref"] == data["label"]),
            **{name: data[name] for name in pt.KEYS}, "cos": data[reader+"_cos"]}


def contrasts(split, level, target, methods, route):
    """Names refer to the recovery scheme and to the chosen guidance separately."""
    main = f"roll75_{level}"
    single = "prior_180_single"
    if split == "dev":
        names = [f"{family}_{level}" for family in ("prior", "direct75", "bridge75", "roll75")]
    else:
        names = [tag for tag in methods if tag != single]
    for tag in names:
        for a, b in ((target, "plain"), (target, "fit"), ("q90", "zero"), ("q90", "fit"),
                     ("q90_15", "zero_15"), ("q90_15", "fit15"), ("q50", "zero"),
                     ("q50_15", "zero_15"), ("late", "q90"), ("fit", "b2"), ("fit", "b1")):
            if a in methods[tag] and b in methods[tag]:
                yield (tag, a), (tag, b)
        if tag != main:
            for a in dict.fromkeys(("plain", "fit", "q90", target)):
                if a in methods[main] and a in methods[tag]:
                    yield (main, a), (tag, a)
    yield (main, target), (single, "fit")
    yield (main, target), (main, "raw")
    if route in PRIMARY or split == "dev":
        yield (main, "fit"), (single, "fit")
        yield (main, "q90"), (single, "fit")


def reader_for(rt):
    if rt in ("clean", "pgd"):
        return "res"
    if rt == "old":
        return "other"
    return rt.split("8_")[0]


def archived():
    root = pt.DOC.parents[1]/"shared_restore/results/baseline/items.csv"
    lookup = {}
    with root.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in ("shared_pair", "shared_ddim") and row["route"] in PRIMARY:
                lookup[row["route"], row["sample"], row["method"]] = row
    return lookup


def check_archive(archive, ids, rt, results):
    for method, variant in (("plain", "shared_ddim"), ("fit", "shared_pair")):
        old = [archive[rt, key, variant] for key in ids]
        current = results[method]
        for field in ("label", "res", "mob", "ref", "rmse", "ssim", "stable_rmse"):
            key = "pair_reference" if field == "ref" else field
            values = np.array([float(r[key]) for r in old])
            np.testing.assert_allclose(current[field], values, rtol=0, atol=2e-6 if "rmse" in field or field == "ssim" else 0)
    return dict(route=rt, n=len(ids), methods=2, verified_fields=7)


def audit(split):
    manifest = pt.read(pt.DOC/"splits"/(split+".json"))
    plan = pt.read(pt.DOC/"test_plan.json")
    ids = manifest["samples"]
    where = pt.DOC/"measurements"
    groups = defaultdict(list)
    for file in sorted(where.glob(f"*/{split}/*/complete.json")):
        groups[file.parent.name].append(file.parents[2].name)
    tgt = plan["chosen"]
    if split == "test":
        archive = archived()
        expected = {*PRIMARY, *(f"{name}8_{a}" for name in EXTERNAL for a in ("pgd", "autoattack"))}
        if set(groups) != expected:
            raise ValueError("Test readers incomplete")
    intervals, replayed, transition, counts, by_class = [], [], [], [], []
    w = None
    for route, names in sorted(groups.items()):
        reader = reader_for(route)
        if split == "test":
            setting = "main" if route in PRIMARY else "transfer"
            registered = {("prior_180_single" if key == "prior_180" else key): value[setting]
                          for key, value in plan["groups"].items() if value[setting] is not None}
            if set(registered) != set(names):
                raise ValueError(f"{route} test groups do not match preregistration")
        raw, prediction = {}, {}
        data = {}
        for tag in names:
            folder = where/tag/split/route
            items = pt.records(folder, ids)
            if split == "test":
                expected = set(registered[tag]["methods"]) | {"raw"}
                if registered[tag]["late"]:
                    expected.add("late")
                if expected != set(items):
                    raise ValueError(f"{route} {tag} has incomplete variants")
            data[tag] = items
            if split == "test" and route in PRIMARY and tag == "prior_180_single":
                replayed.append(check_archive(archive, ids, route, items))
            y = items["raw"]["label"]
            if w is None:
                labels = y.copy()
                w = boot_counts(y)
            np.testing.assert_array_equal(y, labels)
            for k, v in items["raw"].items():
                if k not in ("ref", "edit", "score_gap"):
                    np.testing.assert_array_equal(v, raw.setdefault(k, v))
            if tag.startswith("old_"):
                continue
            for key, item in items.items():
                if key == "raw":
                    continue
                m = pt.measures(item, items["raw"])
                entry = dict(model=tag, route=route, reader=reader, method=key, n=len(ids))
                counts.append(dict(**entry, hit=pt.yes(m[reader]["hit"]), raw=pt.yes(raw[reader] == y),
                                   damaged=pt.yes(m[reader]["damaged"]), repaired=pt.yes(m[reader]["repaired"]),
                                   strict=pt.yes(m[reader]["strict"]), five=pt.yes(m["five"]),
                                   flips=pt.yes(m[reader]["lost"]), gains=pt.yes(m[reader]["gained"]),
                                   external_damaged=pt.yes(m["ext2_damaged"]),
                                   external_strict=pt.yes(m["ext2_strict"])))
                if split == "test" and route in PRIMARY:
                    for label in np.unique(y):
                        selected = y == label
                        by_class.append(dict(**entry, label=int(label), class_n=pt.yes(selected),
                                             original=pt.yes(selected & (raw[reader+"_orig"] == y)),
                                             hit=pt.yes(selected & m[reader]["hit"]),
                                             strict=pt.yes(selected & m[reader]["strict"]),
                                             flips=pt.yes(selected & m[reader]["lost"])))
                if key == tgt["method"] and "fit" in items:
                    base, ref, old, new = [values == y for values in
                                            (items["plain"][reader], item["ref"], items["fit"][reader], item[reader])]
                    for flag, b in (("ref_right", ref), ("ref_wrong", ~ref)):
                        for keep, c in (("base_right", base), ("base_wrong", ~base)):
                            subset = b & c
                            transition.append(dict(**entry, mlp=flag, base=keep, subset=pt.yes(subset),
                                                   both=pt.yes(subset & old & new),
                                                   only_fit=pt.yes(subset & old & ~new),
                                                   only_selected=pt.yes(subset & ~old & new),
                                                   neither=pt.yes(subset & ~old & ~new)))
        jobs = []
        for left, right in dict.fromkeys(contrasts(split, tgt["level"], tgt["method"], data, route)):
            for group, method in (left, right):
                if (group, method) not in prediction:
                    prediction[group, method] = columns(data[group][method], data[group]["raw"], reader)
            a, b = prediction[left], prediction[right]
            jobs.append((left, right, np.column_stack(list(a.values())), np.column_stack(list(b.values()))))
        for left, right, a, b in jobs:
            for item in paired(a, b, w, list(prediction[left])):
                intervals.append(dict(route=route, reader=reader, first=left[0], method=left[1], control=right[0],
                                      baseline=right[1], n=len(ids), **item))
        print("verified", split, route, len(names), len(jobs), flush=True)
    out = pt.DOC/"tables"/split
    pt.write(out/"source.csv", counts)
    pt.write(out/"contrasts.csv", intervals)
    pt.write(out/"disagreements.csv", transition)
    if split == "test":
        pt.write(out/"legacy_replay.csv", replayed)
        pt.write(out/"by_class.csv", by_class)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    audit(parser.parse_args().split)
