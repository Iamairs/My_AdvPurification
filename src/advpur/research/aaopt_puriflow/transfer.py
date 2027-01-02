"""Fixed-classifier attack schedules, kept separate from the initial public scripts."""
from __future__ import annotations

import argparse

import torch
import yaml
from torch.nn.attention import sdpa_kernel, SDPBackend

from ...common.artifacts import atomic_json, file_hash
from ...common.evaluation.arithmetic import evaluation_arithmetic
from . import experiment as e, protocol as p

CONFIG = p.ROOT / "configs/research/aaopt/transfer.yaml"
EXTRA = {name+"_fixed": name for name in p.settings()["groups"]["aaopt"]+p.settings()["groups"]["iosd"]}
METHODS = {**p.METHODS, **{alias:p.METHODS[key] for alias, key in EXTRA.items()}}


def spec():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def settings():
    cfg = p.settings()
    cfg["groups"]["transfer"] = list(EXTRA)
    return cfg


def binding(record, name, route, provenance):
    if name not in EXTRA:
        return e.binding(record, name, route, provenance)
    base = EXTRA[name]
    family = "aaopt" if base.startswith("aaopt") else "scoreopt"
    if provenance[family] != spec()[family]:
        raise ValueError("Wrong fixed-input schedule")
    return dict(e.binding(record, base, route, provenance), method=name,
                transfer_config=file_hash(CONFIG), transfer_source=p.r.rgb.code(__file__))


def build(pipe, name):
    key = EXTRA.get(name, name)
    info = pipe.build(key)
    if name in EXTRA:
        params = spec()
        if key.startswith("aaopt"):
            info["aaopt"] = params["aaopt"]
            pipe.nets[key].spec = p.aa.Recipe(**params["aaopt"])
        else:
            info["scoreopt"] = params["scoreopt"]
            pipe.nets[key].spec = params["scoreopt"]
    return key, info


def evaluate(dataset, family, device, smoke=False):
    cfg = p.settings()
    study = p.r.load(dataset, device)
    full_record = p.record(study)
    if not smoke:
        p.base.bind(p.DOC/dataset/"cohort.json", full_record)
    pipe = p.Pipeline(dataset, device, smoke)
    for name in EXTRA:
        if family != "both" and METHODS[name].stage != family:
            continue
        torch.cuda.reset_peak_memory_stats(device)
        key, info = build(pipe, name)
        if "perturbation" in info and not smoke:
            meta = p.r.sar.read_json(p.pairs.folder(dataset)/"training.json")
            if not meta["stopped"] or meta["best_sha"] != info["perturbation"]["sha256"]:
                raise ValueError("Training must finish before formal evaluation")
        for route in (p.ROUTES[1],) if smoke else p.ROUTES:
            path = e.path_for(dataset, name, route)
            stamp = binding(full_record, name, route, info)
            if path.with_suffix(".json").exists() and not smoke:
                result = e.cache.cached(path, stamp)
                audit = p.r.sar.read_json(path.with_suffix(".json"))["audit"]
            else:
                result, audit = e.apply(study, pipe, key, route, 4 if smoke else len(study.ids), cfg["seed"])
                if not smoke:
                    digest = p.r.sar.save_tensor(path, result)
                    atomic_json(path.with_suffix(".json"), dict(identity=stamp, sha256=digest, audit=audit))
            n = len(result["pred"])
            correct = int((result["pred"] == study.labels[:n]).sum())
            print("smoke" if smoke else "fixed", dataset, name, route, f"{correct}/{n}",
                  "RMSE %.2f SSIM %.4f" % (result["rmse"].mean(), result["ssim"].mean()),
                  "%.1fs %.0fMiB" % (audit["time_s"], audit["peak_mib"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    parser.add_argument("--family", choices=("aaopt", "iosd", "both"), default="both")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        evaluate(args.dataset, args.family, p.r.rgb.only_device(), args.smoke)
