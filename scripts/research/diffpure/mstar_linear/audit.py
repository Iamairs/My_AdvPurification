"""Audit finished weights, and optionally re-count aligned, sampled fixed-transfer results."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.models.diffusion import load_diffusion
from advpur.research.diffpure.mstar_linear import comparison, native, readout, resources, sampled, training, validation
from advpur.research.diffpure.mstar_linear.resources import read_json

DOC = ROOT/"docs/research/diffpure/mstar_linear/results"
READERS = ("resnet18", "mobilenet_v1")
IMAGE_METRICS = ("rmse", "ssim", "bright_iou", "edge_cos", "change_rmse")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def check_records(record, chips, raw, expected, routes):
    if (record["ids"] != chips.ids or record["labels"] != chips.labels.tolist()
            or set(record["results"]) != set(expected)):
        raise ValueError("Samples or variants differ")
    n = len(chips)
    for variant, splits in record["results"].items():
        if set(splits) != set(routes) or set(expected[variant]) != set(routes):
            raise ValueError("Incomplete routes")
        keys = {"resnet18"} if variant == "reference" else {*READERS, *IMAGE_METRICS}
        for route, values in splits.items():
            if set(values) != keys or set(expected[variant][route]) != keys or any(len(v) != n for v in values.values()):
                raise ValueError("Incomplete metrics")
            for key in keys:
                x = values[key]
                if key in READERS:
                    if any(type(i) is not int or not 0 <= i < 10 for i in x):
                        raise ValueError("Invalid prediction")
                    original = raw[route][key]
                    before = [a == b for a, b in zip(original, record["labels"], strict=True)]
                    after = [a == b for a, b in zip(x, record["labels"], strict=True)]
                    totals = dict(correct=sum(after), input_correct=sum(before),
                                  recovered=sum(b and not a for a, b in zip(before, after)),
                                  lost=sum(a and not b for a, b in zip(before, after)))
                    both = sum(a == b == c for a, b, c in zip(splits["clean"][key], x, record["labels"], strict=True))
                    if both != expected[variant][route][key]["both_correct"]:
                        raise ValueError("Incorrect clean/attack intersection")
                    if dict(**totals, both_correct=both) != expected[variant][route][key]:
                        raise ValueError("Changed counts or recovery denominators")
                else:
                    if (not all(map(math.isfinite, x)) or not math.isclose(
                            sum(x)/n, expected[variant][route][key], rel_tol=0, abs_tol=1e-8)):
                        raise ValueError("Changed or non-finite image metric")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(runs):
    cfg = resources.configuration()
    plan = cfg["linear_retraining"]
    data = resources.read_chips(cfg)
    root = resolve_path(plan["output"])
    specs = training.stages(cfg)
    selected, native_report = native.select_native(cfg, data, runs)
    if read_json(root/"native/training.json") != native_report:
        raise ValueError("Native selection differs")
    pair_dir = resolve_path(plan["pairs"])
    pairs = read_json(pair_dir/"manifest.json")
    if pairs["sha256"] != file_hash(pair_dir/"pairs.pt"):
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
    checkpoints = dict(native=selected, **{name: root/name/"last.pt" for name in specs})
    report = dict(version=resources.VERSION, manifest=resources.MANIFEST, classifiers=classifiers,
                  torch=str(torch.__version__), pair_file=relative(pair_dir/"pairs.pt"), pairs=pairs["sha256"],
                  pair_summary=pairs["summary"], native=native_report, stages={})
    trace, seen, readers = [], set(), {}
    for name, path in checkpoints.items():
        folder = root/name
        weights = file_hash(path)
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
        print("checked", name, flush=True)
    report["readouts"] = readers
    if (len(seen) != 6 or len(readers) != 3 or len({r["targets"] for r in readers.values()}) != 1
            or len({r["field"] for r in readers.values()}) != 1
            or len({r["observations"] for r in readers.values()}) != 3):
        raise ValueError("Repeated observations or unpaired MLP targets")
    if (report["stages"]["b0"]["initial"] != report["stages"]["d1"]["initial"]
            or report["stages"]["direct75_20"]["initial"]["order"]
            != report["stages"]["direct75_120"]["initial"]["order"]):
        raise ValueError("Mismatched training draws")
    DOC.mkdir(parents=True, exist_ok=True)
    atomic_json(DOC/"training.json", report)
    write_rows(DOC/"trace.csv", trace)
    print("audited", len(seen), "EMAs,", len(readers), "readouts")
    return report


def audit_sample(report):
    cfg = resources.configuration()
    plan = sampled.settings(cfg)
    root = resolve_path(cfg["linear_retraining"]["output"])/sampled.FOLDER
    complete = read_json(root/"complete.json")
    chips, _, archived = sampled.inputs(cfg)
    arithmetic = complete["arithmetic"]
    if (complete["dataset"] != chips.fingerprint or complete["settings"] != plan
            or complete["torch"] != report["torch"] or list(complete["results"]) != list(sampled.MODELS)
            or arithmetic["policy"] != plan["arithmetic"] or arithmetic["cudnn_allow_tf32"]
            or arithmetic["matmul_allow_tf32"] or not arithmetic["deterministic_algorithms"]
            or arithmetic.get("attention") != "math"):
        raise ValueError("Invalid sample, methods or arithmetic")
    raw = read_json(root/"input/sample_metrics.json")["results"]["input"]
    rows = []
    checked = {}
    for name, digest in complete["results"].items():
        folder = root/name
        summary = read_json(folder/"validation.json")
        p = summary["protocol"]
        is_shared = name in report["readouts"]
        level = training.stages(cfg)[name]["level"] if is_shared else (0 if name == "input" else 120)
        variants = {"reference", "unguided", "final"} if is_shared else {"input" if name == "input" else "final"}
        routes = sampled.routes(name)
        if (summary["n"] != len(chips) or summary["labels_sha256"] != json_hash(chips.labels.tolist())
                or set(summary["summary"]) != variants or digest != file_hash(folder/"validation.json")
                or summary["records"] != file_hash(folder/"sample_metrics.json")
                or summary["preview"] != file_hash(folder/"examples.png")
                or p["source"] != report["stages"].get(name, {}).get("sha256")
                or p["readout"] != report["readouts"].get(name, {}).get("sha256")
                or p["dataset"] != chips.fingerprint or p["classifiers"] != report["classifiers"]
                or p["pairs"] != report["pairs"] or p["profile"] != "benchmark"
                or p["method"] != name or p["validation"] != plan or p["arithmetic"] != arithmetic
                or p["routes"] != list(routes) or p["code"] != file_hash(validation.__file__)
                or p["initial_level"] != level or p["reverse_steps"] != (20 if is_shared else level)
                or p["correction_steps"] != (10 if is_shared else 0) or not p["clip_output"]
                or p["correction_step_gray"] != (.6 if is_shared else 0.)
                or p["examples"] != [chips.ids[i] for i in validation.example_indices(chips)]):
            raise ValueError(f"Inconsistent sampled results for {name}")
        record = read_json(folder/"sample_metrics.json")
        check_records(record, chips, raw, summary["summary"], routes)
        if name == "shared":
            controls = comparison.recount(folder, chips, raw, record["results"])
        checked[name] = dict(seconds=summary["seconds"], field=p["field"], n=len(chips), routes=list(routes),
                             records=summary["records"], sha256=digest, level=level, steps=p["reverse_steps"],
                             correction_steps=p["correction_steps"], correction_step_gray=p["correction_step_gray"])
        for variant, splits in summary["summary"].items():
            for route in routes:
                metrics = splits[route]
                row = dict(name=name, variant=variant, input=route, n=len(chips))
                for key in READERS:
                    for count in ("input_correct", "correct", "recovered", "lost", "both_correct"):
                        row[key+"_"+count] = metrics.get(key, {}).get(count, "")
                row.update({key: metrics.get(key, "") for key in IMAGE_METRICS})
                rows.append(row)
        print("recounted", name, len(routes), "views", flush=True)
    if len({p["field"] for p in checked.values()}) != 1:
        raise ValueError("Unpaired initial noise fields")
    agreement = {}
    for route, pred in archived.items():
        local = torch.tensor(raw[route]["resnet18"])
        agreement[route] = dict(agreed=int((local == pred).sum()), archived_correct=int((pred == chips.labels).sum()),
                                local_correct=int((local == chips.labels).sum()))
    write_rows(DOC/"validation.csv", rows)
    write_rows(DOC/"specialist_metrics.csv", controls)
    atomic_json(DOC/"sample200.json", dict(**complete, checked=checked, agreement=agreement,
                                          output=relative(root), examples=p["examples"],
                                          specialists=comparison.binding(), specialist_csv=file_hash(DOC/"specialist_metrics.csv"),
                                          csv=file_hash(DOC/"validation.csv")))
    print("audited", len(rows), "sampled metric rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-run", action="append", required=True)
    parser.add_argument("--sample", action="store_true", help="Also verify the completed 200-image test sample")
    torch.set_num_threads(3)
    args = parser.parse_args()
    report = audit(args.native_run)
    if args.sample:
        audit_sample(report)
