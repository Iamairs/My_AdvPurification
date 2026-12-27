"""Paired supplementary analyses, including joint inference across fixed reader-specific inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import numpy as np

import contrasts as ct
import pair_tables as pt

PREVIOUS = "prior_180_single"
FAMILIES = ("prior", "direct75", "bridge75", "roll75")
ATTACKS = ("pgd", "autoattack")
MATCH = ("fit", "zero", "q50", "q50_15")


def load(split, route, ids, identity):
    data = {}
    files = sorted((pt.DOC/"measurements").glob(f"*/{split}/{route}/complete.json"))
    if not files:
        raise ValueError(f"No data for {split}/{route}")
    for path in files:
        tag = path.parents[2].name
        protocol = pt.read(path.parent/"protocol.json")
        for field in ("samples", "labels", "source", "readers", "area"):
            if protocol[field] != identity.setdefault(field, protocol[field]):
                raise ValueError(f"Mismatched {field} in {path}")
        original = pt.read(path)["outputs"]["raw"]
        if original != identity.setdefault(("raw", route), original):
            raise ValueError("Inputs differ between methods")
        key = ("v", route, tag.removesuffix("_single"))
        if protocol["refs"]["v"] != identity.setdefault(key, protocol["refs"]["v"]):
            raise ValueError("Reference changed when switching recovery branches")
        items = pt.records(path.parent, ids)
        np.testing.assert_array_equal(identity.setdefault("y", items["raw"]["label"]), items["raw"]["label"])
        for method, d in items.items():
            if method not in ("b1", "b2"):
                np.testing.assert_array_equal(items["plain"]["ref"], d["ref"])
        data[tag] = items
    return data


def aggregate(matrices):
    """Average across readers for a fixed chip *before* resampling chip IDs."""
    if len(matrices) != len(ct.EXTERNAL):
        raise ValueError("Every chip must have all four external source scores")
    values = np.stack(matrices)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("Invalid source comparison")
    return values.mean(axis=0)


def indicators(data, raw, reader):
    m = pt.measures(data, raw)
    v = m[reader]
    return {**ct.columns(data, raw, reader), "repaired_pp": 100.*v["repaired"],
            "damaged_pp": 100.*v["damaged"], "flips_pp": 100.*v["lost"],
            "ext_damaged_pp": 100.*m["ext2_damaged"], "ext_repaired_pp": 100.*m["ext2_repaired"],
            "edge_cos": data["edge_cos"], "bright_iou": data["bright_iou"]}


def comparisons(split, tags):
    """The added low-level and single-path controls do not select a new test candidate."""
    if split == "single_dev":
        for tag in tags:
            for method in ("plain", "fit", "zero", "q50", "q90", "q50_15", "late"):
                yield (tag, method), (tag.removesuffix("_single"), method)
    for tag in tags:
        if split == "detail":
            for method in MATCH:
                yield (tag, method), (tag, "input_"+method)
            yield (tag, "plain"), (tag, "raw")
        for method in ("fit", "q90", "q50", "zero", "q50_15"):
            if method in tags[tag]:
                yield (tag, method), (PREVIOUS, "fit")
                yield (tag, method), (tag, "plain")
        for a, b in (("q50", "zero"), ("q90", "zero"), ("q50", "fit"), ("q50_15", "q50")):
            if {a, b} <= tags[tag].keys():
                yield (tag, a), (tag, b)
        if tag.startswith(("roll75_", "direct75_")):
            family = tag.split("_")[0]
            for name in FAMILIES[:-1]:
                if name == family:
                    continue
                ctrl = tag.replace(family, name, 1)
                if ctrl in tags:
                    for m in ("plain", "fit", "q90", "q50", "zero", "q50_15"):
                        if m in tags[tag] and m in tags[ctrl]:
                            yield (tag, m), (ctrl, m)


def intervals(combos, matrices, fields, w, route, reader):
    for (name, method), (ctrl, baseline) in dict.fromkeys(combos):
        a, b = matrices[name, method], matrices[ctrl, baseline]
        stats = ct.paired(a, b, w, fields)
        for row in stats:
            yield dict(route=route, reader=reader, first=name, method=method, control=ctrl,
                       baseline=baseline, n=len(a), **row)


def matrix(data, reader):
    result, fields = {}, None
    for tag, items in data.items():
        for method, d in items.items():
            stats = indicators(d, items["raw"], reader)
            fields = list(stats)
            result[tag, method] = np.column_stack(list(stats.values()))
    return fields, result


def describe(tag, route, method, items, reader):
    d, raw, plain = items[method], items["raw"], items["plain"]
    m = pt.measures(d, raw)
    y = raw["label"]
    source = m[reader]
    counts = dict(model=tag, route=route, method=method, reader=reader, n=len(y),
                  raw=pt.yes(raw[reader] == y), original=pt.yes(raw[reader+"_orig"] == y),
                  **{k: pt.yes(v) for k, v in source.items()},
                  five=pt.yes(m["five"]), ext2_damaged=pt.yes(m["ext2_damaged"]),
                  ext2_repaired=pt.yes(m["ext2_repaired"]), ext2_strict=pt.yes(m["ext2_strict"]),
                  **{k: pt.avg(d[k]) for k in pt.KEYS}, cosine=pt.avg(d[reader+"_cos"]))
    # The reference belongs to the current ResNet. Do not equate it with the source model.
    return dict(**counts, **{"res_"+k: v for k, v in pt.complement(d, plain).items() if k != "unchanged"})


def secondary(split):
    manifest = pt.read(pt.DOC/"splits"/(split+".json"))
    ids = manifest["samples"]
    base = "dev" if split == "single_dev" else "test"
    if ids != pt.read(pt.DOC/"splits"/(base+".json"))["samples"]:
        raise ValueError("Secondary samples differ from the main comparison")
    routes = sorted({rt for task in manifest["tasks"] for rt in task["routes"]})
    identity, rows, pairs = {}, [], []
    w = None
    for rt in routes:
        tags = load(split, rt, ids, identity)
        controls = load(base, rt, ids, identity)
        if tags.keys() & controls.keys():
            raise ValueError("The study cannot serve as its own control")
        reader = ct.reader_for(rt)
        if w is None:
            w = ct.boot_counts(identity["y"])
        for tag, items in tags.items():
            for kind in items:
                rows.append(describe(tag, rt, kind, items, reader))
        fields, mats = matrix({**tags, **controls}, reader)
        pairs.extend(intervals(comparisons(split, tags), mats, fields, w, rt, reader))
        print("matched", split, rt, len(tags), "models", flush=True)
    out = pt.DOC/"tables"/split
    pt.write(out/"source.csv", rows)
    pt.write(out/"contrasts.csv", pairs)


def external_comparisons(tags):
    selected = pt.read(pt.DOC/"test_plan.json")["chosen"]
    main = selected["model"]
    method = selected["method"]
    for tag in tags:
        if tag != PREVIOUS:
            for m in ("plain", "fit", "q90", "zero", "q50", "q50_15"):
                if m in tags[tag]:
                    yield (tag, m), (PREVIOUS, "fit")
        for m in ("fit", "q90", "q50", "q50_15"):
            if m in tags[tag]:
                yield (tag, m), (tag, "plain")
        for m in MATCH:
            if "input_"+m in tags[tag]:
                yield (tag, m), (tag, "input_"+m)
        if {"zero", "q50"} <= tags[tag]:
            yield (tag, "q50"), (tag, "zero")
    for a, b, kinds in ((main, main.replace("roll75", "bridge75"), ("plain", "fit", method)),
                        ("roll75_20", "direct75_20", ("plain", "fit", "zero", "q50", "q50_15")),
                        ("direct75_120_single", "prior_120_single", ("plain", "fit", "q90")),
                        ("direct75_120_single", "bridge75_120_single", ("plain", "fit", "q90")),
                        ("roll75_120_single", "bridge75_120_single", ("plain", "fit", "q90"))):
        for kind in kinds:
            yield (a, kind), (b, kind)


def external():
    """Each external reader judges its own fixed input for one common original chip."""
    rows, pairs, identity = [], [], {}
    ids = pt.read(pt.DOC/"splits/test.json")["samples"]
    w = None
    for attack in ATTACKS:
        blocks = defaultdict(list)
        methods = None
        for reader in ct.EXTERNAL:
            rt = f"{reader}8_{attack}"
            tags = {}
            for split in ("test", "detail", "single_test", "matched_single"):
                subset = load(split, rt, ids, identity)
                if subset.keys() & tags.keys():
                    raise ValueError("Source measurements must not be repeated")
                tags.update(subset)
            if w is None:
                w = ct.boot_counts(identity["y"])
            fields, matrices = matrix(tags, reader)
            condition = {name: set(data) for name, data in tags.items()}
            if methods is not None and condition != methods:
                raise ValueError("Unequal external protocols")
            methods = condition
            for key, result in matrices.items():
                blocks[key].append(result)
            print("verified independent source", rt, len(matrices), flush=True)
        means = {k: aggregate(v) for k, v in blocks.items()}
        for (tag, method), values in sorted(means.items()):
            stats = {f: pt.avg(values[:, i]) for i, f in enumerate(fields)}
            # These are repeated measurements. n is always the number of unique chips.
            per_model = np.stack(blocks[tag, method])
            correct = per_model[:, :, fields.index("hit_pp")] > 0
            strict = per_model[:, :, fields.index("strict_pp")] > 0
            damaged = per_model[:, :, fields.index("damaged_pp")] > 0
            rows.append(dict(attack=attack, model=tag, method=method, n=len(ids), exposures=correct.size,
                             correct=pt.yes(correct), damaged=pt.yes(damaged), strict=pt.yes(strict),
                             all_correct=pt.yes(correct.all(0)), all_damaged=pt.yes(damaged.all(0)),
                             all_strict=pt.yes(strict.all(0)),
                             worst_reader_pp=round(float(100*correct.mean(1).min()), 6),
                             **stats))
        pairs.extend(intervals(external_comparisons(methods), means, fields, w, attack, "four_own_sources"))
    out = pt.DOC/"tables"
    pt.write(out/"external.csv", rows)
    pt.write(out/"external_contrasts.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("single_dev", "detail", "single_test", "matched_single", "external"))
    for part in p.parse_args().splits:
        if part == "external":
            external()
        else:
            secondary(part)
