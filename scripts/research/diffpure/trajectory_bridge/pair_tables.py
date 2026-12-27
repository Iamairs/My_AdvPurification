"""Offline paired tables. Requires only NumPy and the archived image measurements."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/trajectory_bridge/results"
READERS = ("res", "other", "mob", "vit", "swin", "vgg")
KEYS = ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")
METRICS = (*KEYS, "displacement", "bright_iou", "edge_cos", "edit", "score_gap")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(file):
    with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(file, rows):
    if not rows:
        raise ValueError(f"No records at {file}")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def records(folder, ids):
    file = folder/"items.csv.gz"
    cfg = read(folder/"protocol.json")
    done = read(folder/"complete.json")
    expected = hashlib.sha256(json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if done["sha256"] != sha(file) or cfg["n"] != len(ids) or done["config"] != expected:
        raise ValueError(f"Incorrect measurement packet {folder}")
    samples = {key: {} for key in cfg["variants"]}
    for row in csv_rows(file):
        sub = samples[row.pop("method")]
        sid = row.pop("sample")
        if sid in sub:
            raise ValueError("Repeated chip")
        sub[sid] = row
    if not {"plain", "raw"} <= set(samples):
        raise ValueError("Missing controls")
    data = {}
    for key, items in samples.items():
        if list(items) != ids:
            raise ValueError("Unpaired scores")
        data[key] = {k: np.array([float(row[k]) for row in items.values()]) for k in items[ids[0]]}
        if (not all(np.isfinite(v).all() for v in data[key].values())
                or not np.array_equal(data[key]["label"], data.get("raw", data[key])["label"])):
            raise ValueError("Invalid metric")
    for record in data.values():
        np.testing.assert_array_equal(data["raw"]["label"], record["label"])
    return data


def yes(x):
    return int(np.count_nonzero(x))


def avg(x):
    return round(float(np.mean(x)), 8)


def measures(d, raw):
    y = raw["label"]
    out = {"five": np.logical_and.reduce([d[k] > raw[k] if k == "ssim" else d[k] < raw[k] for k in KEYS])}
    for r in READERS:
        damaged = (raw[r+"_orig"] == y) & (raw["rmse"] > 0) & (raw[r] != y)
        ok = d[r] == y
        repaired = damaged & ok
        out[r] = dict(hit=ok, gained=ok & (raw[r] != y), lost=~ok & (raw[r] == y),
                      damaged=damaged, repaired=repaired, strict=repaired & out["five"] & (d[r+"_cos"] > raw[r+"_cos"]))
    for tag, readers in (("ext", READERS[2:]), ("diff", ("other", "mob"))):
        for metric in ("damaged", "repaired", "strict"):
            out[tag+"2_"+metric] = np.stack([out[r][metric] for r in readers]).sum(0) >= 2
    return out


def complement(d, plain):
    y = plain["label"]
    ref, before, image = d["ref"] == y, plain["res"] == y, d["res"] == y
    return dict(reference=yes(ref), agrees=yes(d["res"] == d["ref"]), gain_over_ref=yes(~ref & image),
                loss_vs_ref=yes(ref & ~image), net_vs_ref=yes(image)-yes(ref),
                wrong_ref_base_right=yes(~ref & before), kept=yes(~ref & before & image),
                spoiled=yes(~ref & before & ~image), corrected_both_wrong=yes(~ref & ~before & image),
                right_ref_base_wrong=yes(ref & ~before), corrected=yes(ref & ~before & image),
                unchanged=yes(d["edit"] == 0))


def summary(tag, route, data):
    raw = data["raw"]
    rows, readers, errors = [], [], []
    for name, d in data.items():
        key = dict(model=tag, route=route, method=name, n=len(d["label"]))
        stats = measures(d, raw)
        row = dict(**key, **{r: yes(stats[r]["hit"]) for r in READERS},
                   **{k: yes(v) for k, v in stats.items() if k not in READERS},
                   **{k: avg(d[k]) for k in METRICS})
        rows.append(row)
        for reader in READERS:
            readers.append(dict(**key, reader=reader, **{k: yes(v) for k, v in stats[reader].items()},
                                original_hit=yes(raw[reader+"_orig"] == raw["label"]), cosine=avg(d[reader+"_cos"])))
        errors.append(dict(**key, **complement(d, data["plain"])))
    return rows, readers, errors


def summarize(split, *, partial=False):
    manifest = read(DOC/"splits"/(split+".json"))
    ids = manifest["samples"]
    if len(set(ids)) != manifest["n"] or set(ids) & set(manifest["calibration"]):
        raise ValueError("Unpaired split")
    tables = [[], [], []]
    baseline = {}
    for folder in sorted((DOC/"measurements").glob("*/"+split+"/*")):
        tag, route = folder.parent.parent.name, folder.name
        if not (folder/"complete.json").exists() and partial:
            continue
        data = records(folder, ids)
        for k, values in data["raw"].items():
            if k not in ("ref", "score_gap", "edit"):
                np.testing.assert_array_equal(values, baseline.setdefault((route, k), values))
        for table, records1 in zip(tables, summary(tag, route, data), strict=True):
            table.extend(records1)
    for title, table in zip(("summary", "readers", "reference"), tables, strict=True):
        write(DOC/"tables"/split/(title+".csv"), table)
    if split == "dev":
        paths = []
        for file in sorted((DOC/"paths").glob("*/*.csv.gz")):
            for step in (1, 5, 10, 15, 20):
                records1 = [r for r in csv_rows(file) if int(r["step"]) == step]
                if [r["sample"] for r in records1] != ids:
                    raise ValueError("Mismatched trajectory taps")
                means = {k: avg([float(r[k]) for r in records1]) for k in records1[0]
                         if k not in ("sample", "label", "step", "level")}
                paths.append(dict(model=file.parent.name, route=file.name.split(".")[0], step=step,
                                  level=records1[0]["level"], n=len(ids), **means))
        if paths:
            write(DOC/"tables/dev/trajectory.csv", paths)
    print(split, len(tables[0]), "rows, each on", len(ids), "paired originals", flush=True)


def history():
    prior = DOC.parents[1]/"shared_restore/results"
    old = DOC.parents[2]/"sar_structure/figures/clean_preservation_20261209"
    ledger = {}
    with (prior/"baseline/items.csv").open("r", encoding="utf-8-sig") as file:
        for record in csv.DictReader(file):
            if record["method"] in ("shared_ddim", "shared_pair"):
                ledger.setdefault((record["route"], record["method"]), {})[record["sample"]] = record
    rows, overlap = [], []
    for rt, src in (("res8_pgd", "pgd"), ("res8_autoattack", "aa"), ("clean", "clean")):
        a, b = [ledger[rt, m] for m in ("shared_ddim", "shared_pair")]
        m = {r["sample"]: r for r in csv_rows(prior/f"direct/primary/foundation/{rt}.csv") if r["source"] == "pair"}
        if not (a.keys() == b.keys() == m.keys() and len(a) == 2425):
            raise ValueError("Historical split mismatch")
        if not all(m[i]["label"] == a[i]["label"] == b[i]["label"] and
                   m[i]["prediction"] == a[i]["pair_reference"] == b[i]["pair_reference"] for i in m):
            raise ValueError("Historical baseline differs")
        y = np.array([m[i]["label"] for i in m])
        ref = np.array([m[i]["prediction"] for i in m])
        before, after = [np.array([part[i]["res"] for i in m]) for part in (a, b)]
        results = complement(dict(res=after, ref=ref, edit=np.ones(len(y))), dict(label=y, res=before))
        results.pop("unchanged")
        rows.append(dict(route=rt, n=len(y), before=yes(before == y), after=yes(after == y), **results))
        for method in ("d0", "d1", "b0", "b1"):
            variants = []
            for seed in (20261114, 20261208):
                cases = {r["sample_id"]: r for r in csv_rows(old/f"{method}_test_{seed}.csv")}
                if cases.keys() != m.keys() or not all(cases[i]["label"] == m[i]["label"] for i in m):
                    raise ValueError("Historical paired cohorts differ")
                variants.append(np.array([cases[i][src+"_prediction"] for i in m]))
            p, q = variants
            agree = p == q
            disagreement = agree & (p != ref)
            overlap.append(dict(route=rt, method=method, reference_wrong=yes(ref != y), seed1=yes((ref != y) & (p == y)),
                                seed2=yes((ref != y) & (q == y)), both=yes(disagreement & (p == y)),
                                disagree=yes(disagreement), reference_right=yes(disagreement & (ref == y)),
                                neither=yes(disagreement & (ref != y) & (p != y))))
    write(DOC/"tables/history.csv", rows)
    write(DOC/"tables/historical_overlap.csv", overlap)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("history", "dev", "test", "single_dev", "single_test", "detail",
                                     "archive_single", "matched_single"))
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.split == "history":
        history()
    else:
        summarize(args.split, partial=args.partial)
