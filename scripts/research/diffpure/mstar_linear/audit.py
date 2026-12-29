"""Independently audit finished weights and re-count clean/PGD results from aligned validation IDs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.models.diffusion import load_diffusion
from advpur.research.diffpure.mstar_linear import native, readout, resources, training, validation
from advpur.research.diffpure.mstar_linear.resources import read_json

DOC = ROOT/"docs/research/diffpure/mstar_linear/results"
ROUTES = ("clean", "pgd10")
READERS = ("resnet18", "mobilenet_v1")
IMAGE_METRICS = ("rmse", "ssim", "bright_iou", "edge_cos", "change_rmse")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def check_records(record, chips, raw, expected):
    if (record["ids"] != chips.ids or record["labels"] != chips.labels.tolist()
            or set(record["results"]) != set(expected)):
        raise ValueError("Samples or variants differ")
    n = len(chips)
    for variant, splits in record["results"].items():
        if set(splits) != set(ROUTES):
            raise ValueError("Incomplete routes")
        keys = {"resnet18"} if variant == "reference" else {*READERS, *IMAGE_METRICS}
        for route, values in splits.items():
            if set(values) != keys or any(len(v) != n for v in values.values()):
                raise ValueError("Incomplete metrics")
            for key in keys:
                x = values[key]
                if key in READERS:
                    if any(not isinstance(i, int) or not 0 <= i < 10 for i in x):
                        raise ValueError("Invalid prediction")
                    original = raw[route][key]
                    before = [a == b for a, b in zip(original, record["labels"], strict=True)]
                    after = [a == b for a, b in zip(x, record["labels"], strict=True)]
                    totals = dict(correct=sum(after), input_correct=sum(before),
                                  recovered=sum(b and not a for a, b in zip(before, after)),
                                  lost=sum(a and not b for a, b in zip(before, after)))
                    if totals != expected[variant][route][key]:
                        raise ValueError("Changed counts or recovery denominators")
                else:
                    if abs(sum(x)/n-expected[variant][route][key]) > 1e-8 or not torch.isfinite(torch.tensor(x)).all():
                        raise ValueError("Changed or non-finite image metric")
        for key in set(READERS) & keys:
            correct = sum(a == b == c for a, b, c in zip(splits["clean"][key], splits["pgd10"][key],
                                                          record["labels"], strict=True))
            if expected[variant]["both_correct"][key] != correct:
                raise ValueError("Incorrect clean/PGD intersection")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(runs):
    cfg = resources.configuration()
    plan = cfg["linear_retraining"]
    data = resources.read_chips(cfg)
    chips = data["val"]
    root = resolve_path(plan["output"])
    complete = read_json(root/"complete.json")
    specs = training.stages(cfg)
    names = ["input", "native", *specs]
    if (complete["profile"] != "benchmark" or complete["split"] != "val" or complete["count"] != len(chips)
            or list(complete["results"]) != names):
        raise ValueError("Need one complete formal queue")
    selected, native_report = native.select_native(cfg, data, runs)
    if read_json(root/"native/training.json") != native_report:
        raise ValueError("Native selection differs")
    pair_dir = resolve_path(plan["pairs"])
    pairs = read_json(pair_dir/"manifest.json")
    if not (complete["pairs"] == pairs["sha256"] == file_hash(pair_dir/"pairs.pt")):
        raise ValueError("Pairs file differs")
    recipe = pairs["recipe"]
    if (recipe["classifier"] != resources.READER or recipe["manifest"] != resources.MANIFEST
            or recipe["attack"] != plan["attack"] or recipe["profile"] != "benchmark"
            or recipe["splits"] != {k: v.fingerprint for k, v in data.items()}):
        raise ValueError("Different pair binding")
    resources.check_pairs(data, recipe, torch.load(pair_dir/"pairs.pt", map_location="cpu", weights_only=True))
    classifiers = {}
    for key, overlay in zip(READERS, (None, plan["validation"]["independent_classifier"]), strict=True):
        settings = load_config(resources.CONFIG, overlays=[overlay])["classifier"] if overlay else cfg["classifier"]
        classifiers[key] = file_hash(resolve_path(settings["checkpoint"]))
        if classifiers[key] != settings["sha256"]:
            raise ValueError("Frozen reader differs from configuration")
    checkpoints = dict(input=None, native=selected, **{name: root/name/"last.pt" for name in specs})
    report = dict(version=resources.VERSION, manifest=resources.MANIFEST, classifiers=classifiers,
                  torch=complete["torch"], pair_file=relative(pair_dir/"pairs.pt"), pairs=pairs["sha256"],
                  pair_summary=pairs["summary"], native=native_report, stages={}, validation={})
    raw = read_json(root/"input/sample_metrics.json")["results"]["input"]
    rows, trace, seen, readers = [], [], set(), {}
    for name, path in checkpoints.items():
        folder = root/name
        weights = file_hash(path) if path else None
        source = None if name == "shared" else selected if name in ("b0", "d1") else checkpoints["shared"]
        if name in specs:
            identity = training.identity(cfg, name, data, pairs, source, torch.device("cuda:0"))
            state = training.verify_checkpoint(path, identity, data)
            meta = read_json(folder/"training.json")
            if (state["step"] != specs[name]["steps"] or meta["step"] != state["step"]
                    or state["trace"] != read_json(folder/"trace.json") or meta["sha256"] != weights
                    or meta["ema"] != state["ema_digest"] or meta["identity"] != identity
                    or meta["stamp"] != state["stamp"]):
                raise ValueError(f"Unverified checkpoint {name}")
            trace.extend(dict(name=name, **r) for r in state["trace"])
            report["stages"][name] = dict(step=state["step"], initial=state["stamp"], streams=meta["stream_digests"],
                                           parent=identity["source"], source_code=identity["code"],
                                           final_interval=state["trace"][-1])
            del state
        if path:
            model_cfg = {**cfg, "diffusion": dict(cfg["diffusion"], checkpoint=str(path))}
            model, _, info = load_diffusion(model_cfg, "cpu")
            ema = resources.tensor_digest(model.state_dict().values())
            if (info["sha256"] != weights or ema in seen or ema != (native_report["best"]["ema"]
                    if name == "native" else meta["ema"]) or any(p.requires_grad for p in model.parameters())):
                raise ValueError("Incorrect, identical or unfrozen EMA")
            seen.add(ema)
            del model
            report["stages"].setdefault(name, {}).update(path=relative(path), sha256=weights, ema=ema)
        if name == "shared" or name.startswith("direct75"):
            reader = read_json(folder/"reader.json")
            identity = readout.reader_identity(cfg, data["train"].fingerprint, path)
            readout.load_readout(folder, identity, "cpu")
            readers[name] = dict(path=relative(folder/"reader.pt"), sha256=reader["sha256"], field=reader["field"],
                                 targets=reader["targets"], observations=reader["observations"], trace=reader["trace"])
        entry = complete["results"][name]
        summary = read_json(folder/"validation.json")
        p = summary["protocol"]
        if (summary["n"] != len(chips) or summary["labels_sha256"] != json_hash(chips.labels.tolist())
                or summary["summary"] != entry["summary"] or entry["sha256"] != file_hash(folder/"validation.json")
                or summary["records"] != file_hash(folder/"sample_metrics.json")
                or summary["preview"] != file_hash(folder/"examples.png")
                or p["source"] != weights or p["readout"] != readers.get(name, {}).get("sha256")
                or p["dataset"] != chips.fingerprint or p["classifiers"] != classifiers
                or p["pairs"] != complete["pairs"] or p["profile"] != "benchmark"
                or p["method"] != name or p["validation"] != plan["validation"]
                or p["examples"] != [chips.ids[i] for i in validation.example_indices(chips)]):
            raise ValueError(f"Inconsistent validation {name}")
        record = read_json(folder/"sample_metrics.json")
        check_records(record, chips, raw, entry["summary"])
        report["validation"][name] = dict(seconds=summary["seconds"], field=p["field"], n=len(chips),
                                           records=summary["records"], sha256=entry["sha256"],
                                           level=p["initial_level"], steps=p["reverse_steps"])
        for variant, routes in entry["summary"].items():
            for split in ROUTES:
                metrics = routes[split]
                row = dict(name=name, variant=variant, input=split, n=len(chips))
                for key in READERS:
                    for count in ("input_correct", "correct", "recovered", "lost"):
                        row[key+"_"+count] = metrics.get(key, {}).get(count, "")
                    row[key+"_both_correct"] = routes["both_correct"].get(key, "")
                row.update({key: metrics.get(key, "") for key in IMAGE_METRICS})
                rows.append(row)
        print("checked", name, flush=True)
    report["readouts"] = readers
    if (len(seen) != 6 or len(readers) != 3 or len({r["targets"] for r in readers.values()}) != 1
            or len({r["field"] for r in readers.values()}) != 1
            or len({r["observations"] for r in readers.values()}) != 3
            or len({p["field"] for p in report["validation"].values()}) != 1):
        raise ValueError("Different validation fields, repeated observations or unpaired MLP targets")
    if (report["stages"]["b0"]["initial"] != report["stages"]["d1"]["initial"]
            or report["stages"]["direct75_20"]["initial"]["order"]
            != report["stages"]["direct75_120"]["initial"]["order"]):
        raise ValueError("Mismatched training draws")
    for route, key in (("clean", "clean"), ("pgd10", "pgd10")):
        if pairs["summary"]["val"][key] != complete["results"]["input"]["summary"]["input"][route]["resnet18"]["correct"]:
            raise ValueError("Incorrect validation inputs or labels")
    DOC.mkdir(parents=True, exist_ok=True)
    atomic_json(DOC/"training.json", report)
    write_rows(DOC/"trace.csv", trace)
    write_rows(DOC/"validation.csv", rows)
    print("audited", len(seen), "EMAs,", len(readers), "readouts,", len(rows), "metric rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-run", action="append", required=True)
    torch.set_num_threads(3)
    audit(parser.parse_args().native_run)
