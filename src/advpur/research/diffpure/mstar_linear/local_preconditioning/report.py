"""Generate paired evidence on the same chip IDs. All inference must have finished before export."""
from __future__ import annotations

import csv
import gzip
from types import SimpleNamespace

import numpy as np

from .....common.artifacts import atomic_json, file_hash, json_hash
from ..cross_attack.checks import overlap
from ..spatial import audit
from . import evaluate as ev, protocol as p

QUALITY = ("rmse", "ssim", "bright_iou", "edge_cos")
COMPARE = ("origin", "others", "all_correct", "clean", "lost_clean", *QUALITY, "mse", "residual",
           "projection", "strict")


def mean(a):
    return float(np.asarray(a, dtype=np.float64).mean())


def paired_values(scores, raw, clean, clean_raw, labels, source):
    """Success intersections are on the same image and the same source, relative to raw input."""
    before = raw[source] == labels
    eligible = (clean_raw[source] == labels) & ~before
    hit = scores[source] == labels
    orig = clean_raw[source] == labels
    other = np.stack([scores[r] == labels for r in ev.READERS if r != source])
    better = (scores["rmse"] < raw["rmse"]) & (scores["ssim"] > raw["ssim"])
    structure = better & (scores["bright_iou"] > raw["bright_iou"]) & (scores["edge_cos"] > raw["edge_cos"])
    all_correct = hit & other.all(0)
    return dict(origin=hit, others=other.mean(0), all_correct=all_correct,
                clean=clean[source] == labels, eligible=eligible, recovered=eligible & hit,
                clean_before=orig, lost_clean=orig & (clean[source] != labels),
                changed_wrong=before & ~hit, improved=structure, strict=eligible & hit & structure,
                all_strict=eligible & all_correct & structure, improved_pair=eligible & hit & better,
                **{k: v for k, v in scores.items() if k not in ev.READERS})


def check_alignment(ref, other):
    keys = ("dataset", "manifest", "readers", "splits", "split", "seed", "n", "fields",
            "ids", "labels", "groups", "batch", "arithmetic")
    if (any(ref[k] != other[k] for k in keys) or len(set(other["ids"])) != other["n"]
            or other["arithmetic"]["policy"] != "strict_fp32"):
        raise ValueError("Unpaired inputs, models or fields")


def vectors(cfg, split, model, level, seed, key):
    stamp, result = ev.read(cfg, split, model, level, seed, key)
    sc = {k: v.numpy() for k, v in result["scores"].items()}
    if (len(sc) == 0 or any(len(v) != stamp["n"] or not np.isfinite(v).all() for v in sc.values())
            or stamp["variant"] != model or stamp["level"] != level or stamp["seed"] != seed):
        raise ValueError("Invalid evaluation rows")
    np.testing.assert_allclose(sc["rmse"]**2, sc["mse"], atol=.0001, rtol=1.e-5)
    return stamp, sc


def pooled(group):
    return {metric: np.mean([case[metric] for case in group.values()], axis=0, dtype=np.float64)
            for metric in next(iter(group.values()))}


def intervals(full, ref, labels):
    if not np.array_equal(labels, np.arange(len(labels)) % 10):
        raise ValueError("Class-stratified interval requires the fixed interleaved row order")
    draws = audit.indices(len(labels))
    a = pooled(full[ref])
    for key, entries in full.items():
        if key == ref:
            continue
        if set(entries) != set(full[ref]):
            raise ValueError("Missing input route")
        b = pooled(entries)
        for metric in COMPARE:
            diff = b[metric]-a[metric]
            yield dict(first=ref, second=key, metric=metric, groups=len(entries), n=len(labels),
                       first_mean=mean(a[metric]), second_mean=mean(b[metric]), **audit.interval(diff, draws))


def per_chip(rows):
    """Compact CSV for independent recomputation. Image tensors stay local."""
    for (tag, key), scores in rows.items():
        for j in range(len(scores["rmse"])):
            yield dict(run=tag, group=key, index=j, **{
                k: int(v[j]) if k in ev.READERS else format(float(v[j]), ".9g") for k, v in scores.items()},
                **{k: "" for k in ("residual", "cross", "projection") if k not in scores})


def save_details(path, rows):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as out:
        import io
        with io.TextIOWrapper(out, encoding="utf8", newline="") as stream:
            writer = None
            for item in per_chip(rows):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(item), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(item)


def summarize(cfg, split, runs, seed, folder, ref="direct_120"):
    if ("raw", 120) not in runs or len(set(runs)) != len(runs):
        raise ValueError("Include one raw_120 record and no duplicates")
    first, _ = vectors(cfg, split, "raw", 120, seed, "clean")
    y = np.asarray(first["labels"])
    directory = p.RESULTS/folder
    directory.mkdir(parents=True, exist_ok=True)
    evidence, info, rows, stats = {}, {}, [], {}
    raw = {}
    for key in first["groups"]:
        stamp, raw[key] = vectors(cfg, split, "raw", 120, seed, key)
        check_alignment(first, stamp)
    for variant, level in runs:
        tag = f"{variant}_{level}"
        stamp, clean = vectors(cfg, split, variant, level, seed, "clean")
        check_alignment(first, stamp)
        info[tag] = {k: stamp[k] for k in ("variant", "level", "weights", "statistics", "code")}
        stats[tag, "clean"] = clean
        evidence[tag] = {}
        for key in sorted(set(first["groups"])-{"clean"}):
            src, attack = key.split("/")
            route, current = vectors(cfg, split, variant, level, seed, key)
            if stamp != route:
                raise ValueError("Mismatched clean and adversarial records")
            np.testing.assert_allclose(clean["mse"]+current["residual"]+current["cross"], current["mse"],
                                       atol=.0005, rtol=1.e-5)
            stats[tag, key] = current
            v = paired_values(current, raw[key], clean, raw["clean"], y, src)
            evidence[tag][key] = v
            rows.append(dict(run=tag, source=src, attack=attack, n=len(y), **{k: mean(x) for k, x in v.items()}))
    macro = []
    for tag, pairs in evidence.items():
        metrics = pooled(pairs)
        macro.append(dict(run=tag, n=len(y), groups=len(pairs), **{k: mean(v) for k, v in metrics.items()}))
        print(tag, "accuracy/clean/others/RMSE/SSIM/edge", *(f"{mean(metrics[k]):.4f}" for k in
              ("origin", "clean", "others", "rmse", "ssim", "edge_cos")))
    p.save_csv(directory/"results.csv", rows)
    p.save_csv(directory/"macro.csv", macro)
    clean_rows = []
    for tag in evidence:
        for reader in ev.READERS:
            before, now = (stats[id_, "clean"][reader] == y for id_ in ("raw_120", tag))
            clean_rows.append(dict(run=tag, reader=reader, n=len(y), before=int(before.sum()), after=int(now.sum()),
                                   lost=int((before & ~now).sum()), fixed=int((~before & now).sum()),
                                   **{k: mean(stats[tag, "clean"][k]) for k in QUALITY}))
    p.save_csv(directory/"clean.csv", clean_rows)
    if split != "val":
        comparisons = list(intervals(evidence, ref, y))
        if "paired_120" in evidence and "gaussian_120" in evidence:
            for other in ("gaussian_120", "condition_120", "global_120"):
                if other in evidence and ref != other:
                    comparisons.extend(intervals({other: evidence[other], "paired_120": evidence["paired_120"]},
                                                  other, y))
        p.save_csv(directory/"intervals.csv", comparisons)
    if split == "test":
        if json_hash(first["ids"]) != ev.SAMPLE_ID:
            raise ValueError("Wrong test sample")
        study = SimpleNamespace(ids=dict(ids=first["ids"], classes=p.read_json(ev.cross.TABLES/"protocol.json")["classes"]))
        p.save_csv(directory/"serials.csv", list(overlap(cfg, study)))
    save_details(directory/"chips.csv.gz", stats)
    atomic_json(directory/"protocol.json", dict(common=first, runs=info,
                bootstrap=dict(samples=audit.SAMPLES, seed=audit.BOOTSTRAP_SEED, unit="stratified_chip_id")
                if split != "val" else None, details=file_hash(directory/"chips.csv.gz")))
    return macro

def archive_training(cfg, methods):
    rows, weights = [], {}
    baseline = p.read_json(p.REPORT)["stages"][p.BASELINE]
    path = p.resolve_path(baseline["path"]).with_name("trace.json")
    for row in p.read_json(path):
        rows.append(dict(run="direct", step=row["step"], loss=row["loss"], disturbed=row["main"],
                         unchanged=row["auxiliary"], time_index=row["time_index"], grad=row["gradient"],
                         seconds=row["seconds"], peak_mib=row["peak_mib"]))
    for method in methods:
        root = p.folder(cfg)/method
        rec = p.read_json(root/"training.json")
        if (rec["stamp"] != baseline["initial"] or rec["sha256"] != file_hash(root/"ema.pt")
                or json_hash(rec["record"]) != rec["spec"]["statistics"]
                or rec["trace"][-1]["step"] != baseline["step"]):
            raise ValueError("Unverified training stage")
        weights[method] = {k: rec[k] for k in ("spec", "stamp", "parameters", "ema", "sha256")}
        rows.extend(dict(run=method, **r) for r in rec["trace"])
    atomic_json(p.RESULTS/"training.json", dict(direct=baseline, adapted=weights))
    p.save_csv(p.RESULTS/"training.csv", rows)


def external_summary(cfg, variants, level):
    base = p.folder(cfg)/"external"
    records = p.read_json(base/"protocol.json")
    rows, table, details = [], [], []
    out = p.RESULTS/f"external_{level}"
    out.mkdir(parents=True, exist_ok=True)
    for name, meta in records.items():
        centres = np.array([max(abs(c["offset_x"]-63.5), abs(c["offset_y"]-63.5)) < 32 for c in meta["crops"]])
        for mode in ("clean", "random_sign"):
            baseline = None
            for method in ["direct", *[v for v in variants if v != "direct"]]:
                rec = p.read_json(base/f"{name}_{mode}_{method}_{level}.json")
                identity = rec["identity"]
                if (identity["meta"] != json_hash(meta) or identity["method"] != method
                        or identity["condition"] != mode or identity["level"] != level):
                    raise ValueError("Wrong transfer protocol")
                item = {k: np.array(v) for k, v in rec["metrics"].items()}
                if method == "direct":
                    baseline = item
                for i in range(meta["n"]):
                    details.append(dict(dataset=name, mode=mode, method=method, index=i, central=int(centres[i]),
                                        **{k: float(v[i]) for k, v in item.items()}))
                for location, mask in (("all", np.ones(len(centres), dtype=bool)), ("off_center", ~centres),
                                       ("central", centres)):
                    rows.append(dict(dataset=name, mode=mode, method=method, level=level, location=location,
                                     n=int(mask.sum()), **{k: mean(v[mask]) for k, v in item.items()}))
                if method != "direct":
                    for k, values in item.items():
                        diff = values-baseline[k]
                        table.append(dict(dataset=name, mode=mode, method=method, metric=k,
                                          delta=mean(diff), improved=int(((diff < 0) if k == "rmse" else (diff > 0)).sum())))
    p.save_csv(out/"fidelity.csv", rows)
    p.save_csv(out/"changes.csv", table)
    p.save_csv(out/"tiles.csv", details)
    atomic_json(out/"protocol.json", {k: {a: b for a, b in v.items() if a != "crops"} |
                                    {"crops_digest": json_hash(v["crops"])} for k, v in records.items()})
