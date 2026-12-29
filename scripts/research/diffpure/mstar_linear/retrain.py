"""Train the linear MSTAR purifiers and their readouts. Test images never enter this script."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import native, resources, training, validation


def release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def execute(cfg, device, root, pair_folder, runs):
    plan = cfg["linear_retraining"]
    data = resources.read_chips(cfg)
    if cfg["profile"] == "smoke":
        selected = native.smoke_source(cfg, data, root)
    else:
        selected, report = native.select_native(cfg, data, runs)
        atomic_json(root/"native/training.json", report)
        print("selected native EMA", report["best"], flush=True)
    classifier, info = resources.frozen_reader(cfg, data, device)
    pair_info = resources.pairs(cfg, data, classifier, info, device, pair_folder)
    checkpoints = {"native": selected}
    for name in training.stages(cfg):
        release(device)
        source = None if name == "shared" else selected if name in ("b0", "d1") else checkpoints["shared"]
        checkpoints[name] = training.train(cfg, data, pair_info, device, name, source, root)
    for name in ("shared", "direct75_120", "direct75_20"):
        release(device)
        model = validation.assemble(cfg, data, classifier, name, checkpoints[name], root/name, device, fit=True)
        del model
    if cfg["profile"] != "smoke":
        print("finished training", list(checkpoints), "and three clean-only readouts", flush=True)
        return
    # End-to-end smoke is confined to a temporary folder and two validation chips.
    release(device)
    readers = {"resnet18": (classifier, info),
               "mobilenet_v1": resources.frozen_reader(cfg, data, device, plan["validation"]["independent_classifier"])}
    results = {}
    for name, checkpoint in {"input": None, **checkpoints}.items():
        release(device)
        folder = root/name
        model = None if checkpoint is None else validation.assemble(
            cfg, data, classifier, name, checkpoint, folder, device)
        result = validation.validate(cfg, data["val"], model, readers, name, checkpoint, pair_info, folder, device)
        results[name] = dict(sha256=file_hash(folder/"validation.json"), summary=result["summary"])
        print("verified", name, result["summary"].get("final", result["summary"].get("input")), flush=True)
        del model
    summary = dict(profile=cfg["profile"], split="val", count=len(data["val"]), pairs=pair_info["sha256"],
                   torch=str(torch.__version__), device=str(device), results=results)
    atomic_json(root/"complete.json", summary)
    print("finished", cfg["profile"], list(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-run", action="append", help="Completed run folder. Repeat chronologically on resume.")
    parser.add_argument("--smoke", action="store_true", help="Use a small CPU fixture, always in a temporary directory")
    args = parser.parse_args()
    if bool(args.native_run) == args.smoke:
        parser.error("Choose either --smoke or --native-run")
    cfg = resources.configuration(args.smoke)
    torch.set_num_threads(3)
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        device = torch.device("cpu")
    else:
        if torch.cuda.device_count() != 1:
            parser.error("Expose a single physical GPU via CUDA_VISIBLE_DEVICES")
        device = torch.device("cuda:0")
        print("using", torch.cuda.get_device_name(device), os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    seed_everything(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    if args.smoke:
        temp = ROOT/"tmp"
        temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp, prefix="linear_smoke_") as tmp:
            execute(cfg, device, Path(tmp)/"run", Path(tmp)/"pairs", [])
    else:
        plan = cfg["linear_retraining"]
        execute(cfg, device, resolve_path(plan["output"]), resolve_path(plan["pairs"]), args.native_run)


if __name__ == "__main__":
    main()
