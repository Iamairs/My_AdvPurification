from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torchvision.models import resnet18

from ..artifacts import atomic_json, file_hash
from ..config import resolve_path
from ..data import MstarDataset, dataset_fingerprint, validate_dataset_config
from ..models.classifier import load_classifier
from ..evaluation.evaluate import evaluate


def verify_resources(config, run, device):
    if config["method"] != "shared":
        raise ValueError("Resource verification is a shared task")
    data = MstarDataset(config["paths"]["mstar"], "test", config["limits"].get("test"))
    validate_dataset_config(data, config)
    model, info = load_classifier(config["paths"]["base_classifier"], device, data.classes, expected_data=dataset_fingerprint(data))
    for key, value in (("classifier_sha256", info["sha256"]), ("manifest_sha256", file_hash(data.manifest_path))):
        expected = config.get("resources", {}).get(key)
        if expected and expected != value:
            raise ValueError(f"Existing resource fingerprint mismatch: {key}")
    payload = torch.load(resolve_path(config["paths"]["base_classifier"]), map_location="cpu", weights_only=True)
    direct = resnet18(weights=None, num_classes=len(data.classes))
    direct.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    direct.load_state_dict(payload["state_dict"], strict=True)
    direct = direct.to(device).eval().requires_grad_(False)
    images = torch.stack([data[i][0] for i in range(min(2, len(data)))]).to(device).requires_grad_(True)
    actual = model(images)
    # Match torchvision Normalize's explicit float32 tensors; Python CUDA scalar
    # division can be fused differently and needlessly changes the reference path.
    mean = images.new_tensor(info["mean"]).reshape(1, 1, 1, 1)
    std = images.new_tensor(info["std"]).reshape(1, 1, 1, 1)
    expected = direct((images - mean) / std)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    gradient = torch.autograd.grad(actual.square().sum(), images)[0]
    if not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("Classifier input gradient is invalid")
    resource = {"classifier": info, "data": dataset_fingerprint(data), "forward_equivalence_verified": True,
                "input_gradient_l2": float(gradient.norm()), "input_range": "[0,1]", "normalization": "inside classifier, once"}
    run.record("resource_verification", resource)
    fingerprint = file_hash(data.manifest_path)
    directory = resolve_path(config["paths"]["data"]) / "shared/mstar_soc" / fingerprint[:12]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "conversion_manifest.json").write_bytes(data.manifest_path.read_bytes())
    for split in ("train", "val", "test"):
        full = MstarDataset(config["paths"]["mstar"], split)
        with (directory / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "label", "class", "depression_degrees", "target_serial"])
            writer.writeheader()
            writer.writerows({"sample_id": r["output"], "label": full.class_to_idx[r["class"]], "class": r["class"],
                              "depression_degrees": r.get("depression_degrees"), "target_serial": r.get("target_serial")} for r in full.records)
    atomic_json(directory / "resources.json", resource)
    atomic_json(resolve_path(config["paths"]["checkpoints"]) / "registry/shared/mstar_resnet18_existing.json", resource)
    summary = evaluate(config, run, device)
    original_metrics = config["paths"].get("base_metrics")
    if original_metrics and resolve_path(original_metrics).is_file():
        original = json.loads(resolve_path(original_metrics).read_text(encoding="utf-8"))
        comparison = {"source_accuracy": original["test"]["accuracy"], "source_count": original["test"]["total"],
                      "current_accuracy": summary["clean_accuracy"], "current_count": summary["count"],
                      "comparable_full_set": summary["count"] == original["test"]["total"]}
        if comparison["comparable_full_set"] and summary["clean_correct"] != original["test"]["correct"]:
            raise AssertionError("Reloaded classifier predictions differ in full-test accuracy; inspect preprocessing")
        run.record("existing_result_comparison", comparison)
    return summary
