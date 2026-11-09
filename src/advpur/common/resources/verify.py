from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torchvision.models import resnet18

from ..artifacts import atomic_json, file_hash
from ..config import resolve_path
from ..data import make_dataset, source_manifest, dataset_fingerprint
from ..models.classifier import load_classifier
from ..evaluation.evaluate import evaluate


def verify_resources(config, run, device):
    if config["method"] != "shared":
        raise ValueError("Resource verification is a shared task")
    data = make_dataset(config, "test")
    classifier_path = config["classifier"].get("checkpoint") or config["paths"]["base_classifier"]
    model, info = load_classifier(classifier_path, device, data.classes, expected_data=dataset_fingerprint(data), settings=config["classifier"])
    for key, value in (("classifier_sha256", info["sha256"]), ("manifest_sha256", data.manifest_sha256)):
        expected = config.get("resources", {}).get(key)
        if expected and expected != value:
            raise ValueError(f"Existing resource fingerprint mismatch: {key}")
    images = torch.stack([data[i][0] for i in range(min(2, len(data)))]).to(device).requires_grad_(True)
    actual = model(images)
    if info['architecture'] == 'torchvision_resnet18_gray_mstar':
        payload = torch.load(resolve_path(classifier_path), map_location='cpu', weights_only=True)
        direct = resnet18(weights=None, num_classes=len(data.classes))
        direct.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        direct.load_state_dict(payload['state_dict'], strict=True)
        direct = direct.to(device).eval().requires_grad_(False)
        mean = images.new_tensor(info['mean']).reshape(1, -1, 1, 1)
        std = images.new_tensor(info['std']).reshape(1, -1, 1, 1)
        torch.testing.assert_close(actual, direct((images-mean)/std), rtol=1e-5, atol=1e-6)
    if actual.shape != (len(images), len(data.classes)) or not torch.isfinite(actual).all():
        raise AssertionError('Classifier output shape/values differ from dataset classes')
    gradient = torch.autograd.grad(actual.square().sum(), images)[0]
    if not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise AssertionError("Classifier input gradient is invalid")
    resource = {"classifier": info, "data": dataset_fingerprint(data), "forward_equivalence_verified": info["architecture"] == "torchvision_resnet18_gray_mstar",
                "input_gradient_l2": float(gradient.norm()), "input_range": "[0,1]", "normalization": "inside classifier, once", "channels": data.channels}
    run.record("resource_verification", resource)
    fingerprint = data.manifest_sha256
    directory = resolve_path(config["paths"]["data"]) / "shared" / config["dataset"]["name"] / fingerprint[:12]
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "dataset_manifest.json", source_manifest(data))
    for split in ("train", "val", "test"):
        full = make_dataset(config, split, full=True)
        with (directory / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "label", "class", "depression_degrees", "target_serial"])
            writer.writeheader()
            writer.writerows({"sample_id": r["output"], "label": full.class_to_idx[r["class"]], "class": r["class"],
                              "depression_degrees": r.get("depression_degrees"), "target_serial": r.get("target_serial")} for r in full.records)
    atomic_json(directory / "resources.json", resource)
    atomic_json(resolve_path(config["paths"]["checkpoints"]) / "registry/shared" / config["dataset"]["name"] / (config["classifier"]["name"]+".json"), resource)
    summary = evaluate(config, run, device)
    original_metrics = config['dataset'].get('baseline_metrics', config["paths"].get("base_metrics"))
    if original_metrics and resolve_path(original_metrics).is_file():
        original = json.loads(resolve_path(original_metrics).read_text(encoding="utf-8"))
        comparison = {"source_accuracy": original["test"]["accuracy"], "source_count": original["test"]["total"],
                      "current_accuracy": summary["clean_accuracy"], "current_count": summary["count"],
                      "comparable_full_set": summary["count"] == original["test"]["total"]}
        if comparison["comparable_full_set"] and summary["clean_correct"] != original["test"]["correct"]:
            raise AssertionError("Reloaded classifier predictions differ in full-test accuracy; inspect preprocessing")
        run.record("existing_result_comparison", comparison)
    return summary
