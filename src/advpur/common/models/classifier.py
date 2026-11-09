from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18

from ..artifacts import file_hash
from ..config import resolve_path


class Normalize(nn.Module):
    def __init__(self, mean: float, std: float):
        super().__init__()
        if std <= 0:
            raise ValueError("std must be positive")
        self.register_buffer("mean", torch.tensor(float(mean)).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(float(std)).view(1, 1, 1, 1))

    def forward(self, x):
        return (x - self.mean.to(x)) / self.std.to(x)


class MstarClassifier(nn.Module):
    def __init__(self, classes: int, mean: float, std: float):
        super().__init__()
        self.normalize = Normalize(mean, std)
        self.backbone = resnet18(weights=None, num_classes=classes)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)

    def forward(self, x):
        return self.backbone(self.normalize(x))


def load_classifier(path, device="cpu", expected_classes=None, trainable=False, expected_data=None):
    path = resolve_path(path)
    notice = path.with_suffix(".data_quality_notice.json")
    if notice.is_file():
        import json
        if json.loads(notice.read_text(encoding="utf-8")).get("status") == "retracted":
            raise ValueError(f"Classifier was retracted after data decoding repair: {path.name}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if expected_data:
        expected = expected_data.get("manifest_sha256")
        if expected and payload.get("dataset_manifest_sha256") != expected:
            raise ValueError("Classifier and dataset manifest differ; regenerate the classifier on the current dataset")
        version = expected_data.get("dataset_version")
        if version and payload.get("dataset_version") != version:
            raise ValueError("Classifier dataset version differs from input dataset")
    architecture = payload.get("architecture")
    if architecture != "torchvision_resnet18_gray_mstar":
        raise ValueError(f"Unexpected classifier architecture: {architecture}")
    classes = payload["class_names"]
    if expected_classes is not None and classes != list(expected_classes):
        raise ValueError("Checkpoint class order does not match data")
    if payload.get("class_to_index") != {c: i for i, c in enumerate(classes)}:
        raise ValueError("Checkpoint class index mapping is inconsistent")
    model = MstarClassifier(len(classes), payload["normalization_mean"], payload["normalization_std"])
    model.backbone.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(trainable)
    return model, {"path": str(path), "sha256": file_hash(path), "classes": classes,
                   "mean": payload["normalization_mean"], "std": payload["normalization_std"],
                   "image_size": payload["image_size"], "architecture": architecture,
                   "profile": payload.get("profile", "imported_existing"), "source_run": payload.get("run_id"),
                   "dataset_version": payload.get("dataset_version"), "dataset_manifest_sha256": payload.get("dataset_manifest_sha256")}


def classifier_payload(model, classes, config, **extra):
    return {"format": "advpur_classifier_v1", "architecture": "torchvision_resnet18_gray_mstar",
            "state_dict": model.backbone.state_dict(), "class_names": list(classes),
            "class_to_index": {c: i for i, c in enumerate(classes)}, "normalization_mean": float(model.normalize.mean.item()),
            "normalization_std": float(model.normalize.std.item()), "image_size": config["dataset"]["image_size"],
            "dataset_version": config.get("dataset", {}).get("version"),
            "dataset_manifest_sha256": config.get("resources", {}).get("manifest_sha256"),
            "profile": config["profile"], "method": config["method"], **extra}
