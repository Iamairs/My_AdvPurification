"""Read the supplied classifier attacks and check the audited purifiers on a common test sample."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.config import load_config, resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.mstar_linear import comparison, inference, resources, sampled, validation


def run(cfg, device, arithmetic):
    report = resources.read_json(inference.RECORDS/"training.json")
    if (report["manifest"] != resources.MANIFEST or set(report["stages"]) != set(sampled.MODELS)-{"input"}
            or set(report["readouts"]) != {"shared", "direct75_120", "direct75_20"}):
        raise ValueError("Audit all six models and three readouts before sampling")
    chips, sources, _ = sampled.inputs(cfg)
    plan = sampled.settings(cfg)
    root = resolve_path(cfg["linear_retraining"]["output"])/sampled.FOLDER
    readers = {}
    for settings in (cfg["classifier"], load_config(resources.CONFIG, overlays=[plan["independent_classifier"]])["classifier"]):
        readers[settings["name"]] = load_classifier(settings["checkpoint"], device, chips.fingerprint["classes"],
                                                     expected_data=chips.fingerprint, settings=settings)
    if {key: info["sha256"] for key, (_, info) in readers.items()} != report["classifiers"]:
        raise ValueError("Unexpected classifier weights")
    results = {}
    for name in sampled.MODELS:
        gc.collect()
        torch.cuda.empty_cache()
        checkpoint = None
        model = None
        if name != "input":
            checkpoint = resolve_path(report["stages"][name]["path"])
            model, classifier = inference.load_trained(name, device)
            del classifier
        result = validation.validate(cfg, chips, model, readers, name, checkpoint, {"sha256": report["pairs"]},
                                     root/name, device, sources=sources, arithmetic=arithmetic,
                                     comparison=comparison if name == "shared" else None)
        results[name] = file_hash(root/name/"validation.json")
        totals = result["summary"]["input" if model is None else "final"]
        print(name, {k: v["resnet18"]["correct"] for k, v in totals.items()}, "/", len(chips), flush=True)
        del model
    atomic_json(root/"complete.json", dict(settings=plan, dataset=chips.fingerprint, results=results,
                                          torch=str(torch.__version__), device=torch.cuda.get_device_name(device),
                                          arithmetic=arithmetic))
    print("finished", plan["scope"], len(chips), flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one GPU via CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic(sampled.settings(cfg)["arithmetic"]) as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
