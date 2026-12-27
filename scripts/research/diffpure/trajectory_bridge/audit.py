"""Verify released tables, matched training budgets and optional local floating-point outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np

import pair_tables as pt

SIZES = {"dev": 253, "test": 2425, "single_dev": 253, "single_test": 2425, "detail": 2425,
         "archive_single": 253, "matched_single": 2425}


def hash_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def train_ledgers(partial=False):
    expected = {f"{g}_{t}" for g in ("direct75", "bridge75", "roll75") for t in (20, 40, 120)}
    expected.update(("clean_120", "direct_120", "bridge_120"))
    rows = []
    matched = {}
    for file in sorted((pt.DOC/"train").glob("*/complete.json")):
        name = file.parent.name
        cfg = pt.read(file.parent/"protocol.json")
        done = pt.read(file)
        trace = file.parent/"trace.csv"
        metrics = pt.csv_rows(trace)
        if (hash_object(cfg) != done["protocol"] or pt.sha(trace) != done["trace"]
                or [int(r["step"]) for r in metrics] != list(range(100, 4001, 100))
                or cfg["steps"] != done["step"] or cfg["steps"] != 4000 or cfg["batch"] != 8
                or cfg["source"]["parameters"] != 23777218 or cfg["train_classifier"]
                or cfg["data"]["n"] != 2334 or done["ema"] == cfg["source"]["ema"]
                or not all(math.isfinite(float(v)) for r in metrics for v in r.values())):
            raise ValueError(f"{name} incomplete training")
        if name != f"{cfg['group']}_{cfg['level']}" or name not in expected:
            raise ValueError("Unregistered training group")
        for key in ("seed", "order", "data", "source", "lr", "ema", "adamw_decay", "precision",
                    "objective", "fields", "max_norm"):
            if cfg[key] != matched.setdefault(key, cfg[key]):
                raise ValueError(f"{name} differing draw or optimizer setting {key}")
        extra = 19000 if name.startswith("roll75") else 0
        if extra != done["extra_forward_batches"] or extra != int(metrics[-1]["rollout_forwards"]):
            raise ValueError(f"Incorrect number of model calls for {name}")
        rows.append(dict(model=name, train=cfg["data"]["n"], steps=cfg["steps"], batch=cfg["batch"],
                         clean_slots=cfg["clean_slots"], extra_forward_batches=extra,
                         loss_first100=metrics[0]["loss"], loss_last100=metrics[-1]["loss"],
                         grad_last100=metrics[-1]["grad"], peak_mib=done["peak_mib"],
                         seconds=done["seconds"], sha256=done["sha256"]))
    if not partial and ({r["model"] for r in rows} != expected or len({r["sha256"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete or duplicated model series")
    if rows:
        pt.write(pt.DOC/"tables/training.csv", rows)
        print("verified independent final training records", len(rows), flush=True)


def check_mlp(partial=False):
    rows = []
    for file in sorted((pt.DOC/"readers").glob("*/complete.json")):
        done = pt.read(file)
        cfg = pt.read(file.parent/"protocol.json")
        tag = file.parent.name
        weights = pt.read(pt.DOC/"train"/tag/"complete.json")
        trace = pt.csv_rows(file.parent/"trace.csv")
        if (weights["sha256"] != cfg["checkpoint"] or cfg["epochs"] != 60
                or cfg["seed"] != 2501 or cfg["data"]["n"] != 2334 or done["protocol"] != hash_object(cfg)
                or [int(r["epoch"]) for r in trace] != list(range(10, 61, 10))
                or not all(math.isfinite(float(r["loss"])) for r in trace)):
            raise ValueError(f"Invalid clean-only regression {tag}")
        rows.append(dict(model=tag, epochs=cfg["epochs"], seed=cfg["seed"], target=done["target"],
                         observed=done["observed"], reader=done["reader"], loss=trace[-1]["loss"]))
    if rows:
        if len({r["target"] for r in rows}) != 1 or len({r["observed"] for r in rows}) != len(rows):
            raise ValueError("Mismatched or reused MLP observations")
        pt.write(pt.DOC/"tables/readouts.csv", rows)
        print("verified paired MLP fits", len(rows), flush=True)
    if not partial and len(rows) != 12:
        raise ValueError("Missing regressions")


def check_split(split, local):
    inventory = pt.read(pt.DOC/"splits"/(split+".json"))
    ids, cal = inventory["samples"], inventory["calibration"]
    if (len(set(ids)) != SIZES[split] or set(ids) & set(cal) or len(set(cal)) != 160
            or not all(i.startswith("val/") for i in cal)):
        raise ValueError("Invalid partition")
    for f in (pt.DOC/"calibration").glob("*.json"):
        cfg = pt.read(f)
        tables = {k: np.array(v) for k, v in cfg["thresholds"].items()}
        if (cfg["ids"] != cal or not all(v.shape == (20, 10) and np.isfinite(v).all() for v in tables.values())
                or np.any(tables["zero"] != 0) or np.any(tables["q50"] < 0) or np.any(tables["q50"] > tables["q90"])):
            raise ValueError("Non-monotone or incorrectly calibrated intervals")
    output = pt.DOC/"tables"/split
    items = pt.csv_rows(output/"summary.csv")
    summaries = {(r["model"], r["route"], r["method"]): r for r in items}
    if len(summaries) != len(items):
        raise ValueError("Duplicate output")
    if "tasks" in inventory:
        expected = set()
        for task in inventory["tasks"]:
            use_one = split.startswith("single_") or split.endswith("_single")
            name = f"{task['group']}_{task['level']}"+("_single" if use_one else "")
            for rt in task["routes"]:
                for method in [*task["methods"], "raw"]+(["late"] if split == "single_dev" else []):
                    expected.add((name, rt, method))
        if expected != set(summaries):
            raise ValueError("Missing or unexpected single-path measurement")
    counted = 0
    readers, equal_outputs = {}, {}
    if local:
        import experiment as ex
        import torch
        torch.set_num_threads(3)
    for file in sorted((pt.DOC/"measurements").glob("*/"+split+"/*/complete.json")):
        tag, rt = file.parents[2].name, file.parent.name
        cfg, done = pt.read(file.parent/"protocol.json"), pt.read(file)
        if (cfg["samples"] != hash_object(ids) or cfg["labels"] != inventory["labels"]
                or cfg["source"] != inventory["parent"] or cfg["route"] != rt or cfg["tag"] != tag
                or cfg["readers"] != readers.setdefault("nets", cfg["readers"])
                or len(set(cfg["readers"].values())) != 6):
            raise ValueError("Unpaired measurement identities")
        records = pt.records(file.parent, ids)
        if set(records) != set(done["outputs"]) or (done["outputs"]["plain"] != cfg["base"]
                or done["outputs"]["raw"] != equal_outputs.setdefault(rt, done["outputs"]["raw"])):
            raise ValueError("Wrong saved images")
        data = pt.summary(tag, rt, records)
        for row in data[0]:
            saved = summaries[tag, rt, row["method"]]
            if {k: str(v) for k, v in row.items()} != saved:
                raise ValueError("Summary differs from the original observations")
            counted += 1
        for row in data[2]:
            if (row["gain_over_ref"]-row["loss_vs_ref"] != row["net_vs_ref"]
                    or row["wrong_ref_base_right"] != row["spoiled"]+row["kept"]):
                raise ValueError("Invalid disagreement partition")
        if local:
            f = ex.TEMP/"endpoints"/tag/split/(rt+".pt")
            if ex.s.sha(f) != done["cache"]:
                raise ValueError(f"Wrong image file {f}")
            batch = ex.s.load(f, [done["config"]])
            for method, tensor in batch.items():
                if (ex.s.ct.fingerprint([tensor]) != done["outputs"][method] or len(tensor) != len(ids)
                        or not tensor.isfinite().all() or tensor.min() < 0 or tensor.max() > 1):
                    raise ValueError(f"Image hash/value mismatch at {tag}/{rt}/{method}")
            del batch
    if counted != len(items):
        raise ValueError("Incomplete measurements")
    print(split, "verified", len(items), "individual conditions and", counted*len(ids), "records", flush=True)


def check_tolerance(split):
    root = pt.DOC/"tolerance"/split
    expected = 18 if split == "dev" else 12
    ids = pt.read(pt.DOC/"splits"/(split+".json"))["samples"]
    merged = []
    for path in sorted(root.glob("*/*/complete.json")):
        tag, rt = path.parents[1].name, path.parent.name
        meta = pt.read(path)
        folder = pt.DOC/"measurements"/tag/split/rt
        config = pt.read(folder/"protocol.json")
        proof = {k: v for k, v in meta.items() if k not in ("protocol", "rows", "items")}
        if (hash_object(proof) != meta["protocol"] or hash_object(config) != meta["packet"]
                or hash_object(pt.read(pt.DOC/"calibration"/(tag+".json"))) != meta["thresholds"]
                or config["readers"]["res"] != meta["classifier"]
                or pt.sha(path.parent/"summary.csv") != meta["rows"]
                or pt.sha(path.parent/"items.csv.gz") != meta["items"]):
            raise ValueError(f"{path} inconsistent tolerance evidence")
        summary = pt.csv_rows(path.parent/"summary.csv")
        observations = pt.csv_rows(path.parent/"items.csv.gz")
        if (len(observations) != 4*len(ids) or len(summary) != 4
                or {r["kind"] for r in summary} != {"q50", "q90", "q50_15", "q90_15"}):
            raise ValueError("Missing or repeated threshold")
        for r in summary:
            samples = [v for v in observations if v["kind"] == r["kind"]]
            if ([v["sample"] for v in samples] != ids or int(r["n"]) != len(ids)
                    or tag != r["model"] or rt != r["route"]):
                raise ValueError("Different query set")
            for col in samples[0].keys()-{"sample", "label", "kind", "initial", "residual"}:
                v = np.array([int(item[col]) for item in samples])
                if not np.isin(v, (0, 1)).all() or int(v.sum()) != int(r[col]):
                    raise ValueError(f"{tag}/{rt} inconsistent {col}")
            for v in samples:
                if (int(v["missed_inside"])+int(v["missed_outside"]) != int(v["missed_right"])
                        or (v["ends_inside"] == v["separated"] == "1" and v["follows"] == "0")):
                    raise ValueError("Inconsistent bound or failure partition")
        merged.extend(summary)
    if len(merged) != 4*expected or merged != pt.csv_rows(pt.DOC/"tables"/split/"tolerance.csv"):
        raise ValueError(f"{split} missing tolerance measurements")
    print(split, "verified tolerance diagnostics", len(merged), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--bands", action="store_true")
    parser.add_argument("--splits", nargs="*", default=[], choices=tuple(SIZES))
    args = parser.parse_args()
    train_ledgers(args.partial)
    check_mlp(args.partial)
    for split in args.splits:
        check_split(split, args.local)
        if args.bands and not split.endswith("_single"):
            check_tolerance(split)


if __name__ == "__main__":
    main()
