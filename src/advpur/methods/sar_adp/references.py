from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import resolve_path
from ...common.data import MstarDataset, make_loader, dataset_fingerprint, validate_dataset_config
from ...common.models.upstream import sar_cam_modules


class LeeFilter(nn.Module):
    def __init__(self, window=7, looks=1):
        super().__init__()
        self.window, self.looks = int(window), float(looks)
        if self.window % 2 != 1 or self.window < 1 or self.looks <= 0:
            raise ValueError("Invalid Lee filter settings")

    def forward(self, x):
        pad = self.window // 2
        mean = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), self.window, stride=1)
        second = F.avg_pool2d(F.pad(x*x, (pad, pad, pad, pad), mode="reflect"), self.window, stride=1)
        variance = (second - mean.square()).clamp_min(0)
        noise = mean.square() / self.looks
        weight = (variance - noise).clamp_min(0) / variance.clamp_min(1e-12)
        return (mean + weight.clamp(max=1) * (x-mean)).clamp(0, 1)


def build_teacher(config, device, trainable=False, settings=None):
    settings = settings or config["sar_adp"]["teacher"]
    kind = settings["type"]
    path = settings.get("checkpoint")
    info = {"type": kind, "path": None, "sha256": None, "settings": settings}
    if kind == "lee":
        if config["profile"] != "smoke" and not config["sar_adp"].get("allow_nonpaper_teacher", False):
            raise ValueError("Lee is a diagnostic ablation, not the paper's SAR-CAM/Trans-SAR teacher")
        model = LeeFilter(settings.get("window", 7), settings.get("looks", 1))
    elif kind == "trans_sar":
        if trainable:
            raise ValueError("Native TransSAR adapter uses the released pretrained teacher; use its upstream training entry for retraining")
        if settings.get("input_space", "display") != "display":
            raise ValueError("Released TransSAR test.py uses display images; do not silently relabel its domain")
        from .trans_sar import TransSARTeacher
        if not path:
            raise FileNotFoundError("Released TransSAR checkpoint path is required")
        model = TransSARTeacher(path, device)
    elif kind == "torchscript":
        if not path:
            raise FileNotFoundError("TorchScript teacher checkpoint required")
        model = torch.jit.load(str(resolve_path(path)), map_location=device)
    elif kind == "sar_cam":
        module, _ = sar_cam_modules()
        model = module.Model(scale=2, in_channels=1, channels=int(settings.get("channels", 128)), kernel_size=3, stride=1, dilation=1, bias=True)
        if path:
            saved = torch.load(resolve_path(path), map_location="cpu", weights_only=True)
            if saved.get("format") == "advpur_teacher_v1":
                if saved["channels"] != int(settings.get("channels", 128)):
                    raise ValueError("Teacher channel setting differs from checkpoint")
                if config["profile"] != "smoke" and saved.get("profile") == "smoke":
                    raise ValueError("Smoke teacher cannot generate formal references")
                if saved.get("input_space") != settings.get("input_space", "display"):
                    raise ValueError("Teacher input domain differs from its training domain")
                saved = saved["state_dict"]
            model.load_state_dict(saved, strict=True)
        elif trainable:
            model.initialize_weights()
        elif not config.get("allow_untrained", False):
            raise FileNotFoundError("SAR-CAM weights required; train the teacher or supply an official-compatible checkpoint")
    else:
        raise ValueError(f"Unknown teacher type: {kind}")
    if path:
        path = resolve_path(path)
        info.update(path=str(path), sha256=file_hash(path))
    return model.to(device).eval().requires_grad_(trainable), info


def map_domain(x, settings, source_manifest, inverse=False):
    domain = settings.get("input_space", "display")
    if domain == "display":
        return x
    if domain not in {"amplitude", "intensity"}:
        raise ValueError("teacher input_space must be display, amplitude or intensity")
    representation = source_manifest.get("gray_representation")
    if representation == "sqrt_amplitude":
        # v3: display=sqrt(clip(A/A_max,0,1)); return relative amplitude
        # or relative intensity, not physical units lost by clipping/quantization.
        if inverse:
            return x.clamp(0, 1).pow(.25 if domain == "intensity" else .5)
        return x.clamp(0, 1).pow(4 if domain == "intensity" else 2)
    if representation == "amplitude":
        return x.clamp(0, 1).sqrt() if inverse and domain == "intensity" else x.square() if domain == "intensity" else x
    if "display_clip_db" not in source_manifest:
        raise ValueError("Unknown display mapping; refusing to assume legacy log-amplitude conversion")
    low, high = source_manifest["display_clip_db"]
    if inverse:
        amplitude = x.clamp_min(1e-12).sqrt() if domain == "intensity" else x.clamp_min(1e-12)
        db = 20 * amplitude.log10() + high
        return ((db-low)/(high-low)).clamp(0, 1)
    amplitude = torch.pow(10.0, ((x * (high-low) + low) - high) / 20)
    return amplitude.square() if domain == "intensity" else amplitude


@torch.no_grad()
def build_references(config, run, device):
    purpose = config["sar_adp"].get("reference_purpose", "shared")
    if purpose not in {"shared", "diffusion", "classifier"}:
        raise ValueError("reference_purpose must be shared/diffusion/classifier")
    teacher = config["sar_adp"].get(purpose + "_teacher") or config["sar_adp"]["teacher"]
    model, teacher_info = build_teacher(config, device, settings=teacher)
    source_root = resolve_path(config["paths"]["mstar"])
    source = json.loads((source_root / "conversion_manifest.json").read_text(encoding="utf-8"))
    source_hash = file_hash(source_root / "conversion_manifest.json")
    splits = config["sar_adp"].get("reference_splits", ["train", "val"])
    if not splits or len(set(splits)) != len(splits) or not set(splits).issubset({"train", "val", "test"}):
        raise ValueError("Invalid reference splits")
    datasets = {split: MstarDataset(source_root, split, config["limits"].get(split)) for split in splits}
    for data in datasets.values():
        validate_dataset_config(data, config)
    recipe = {"teacher": teacher_info, "purpose": purpose, "source_manifest_sha256": source_hash, "splits": splits,
              "source_fingerprints": {split: dataset_fingerprint(data) for split, data in datasets.items()},
              "limits": {s: config["limits"].get(s) for s in splits}, "profile": config["profile"],
              "output": "float32_npy_[0,1]", "code_sha256": run.meta["source_sha256"], "seed": config["seed"]}
    digest = json_hash(recipe)
    destination = resolve_path(config["paths"]["data"]) / "derived/sar_adp" / config["dataset"]["name"] / digest[:16]
    # Interrupted outputs are never silently reused as a complete dataset.
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if not manifest_path.is_file():
            raise FileExistsError(f"Incomplete references exist at {destination}; choose a new recipe or inspect/remove that directory explicitly")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("recipe_sha256") != digest:
            raise ValueError("Reference recipe collision")
        for record in manifest["records"]:
            if file_hash(destination / record["output"]) != record["sha256"]:
                raise ValueError("Existing reference content changed")
        run.record("references", {"path": str(destination), "reused": True, "recipe_sha256": digest})
        return destination
    destination.mkdir(parents=True)
    records = []
    for split in splits:
        data = datasets[split]
        for images, _, ids in make_loader(data, {"batch_size": config["evaluation"]["batch_size"], "workers": config.get("workers", 0)}):
            inputs = map_domain(images.to(device), teacher, source)
            outputs = model(inputs)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            if outputs.shape != inputs.shape or not torch.isfinite(outputs).all():
                raise ValueError("Teacher returned invalid tensor")
            outputs = map_domain(outputs.clamp(0, 1), teacher, source, inverse=True).cpu()
            for sid, value in zip(ids, outputs):
                relative = str(Path(sid).with_suffix(".npy")).replace("\\", "/")
                path = destination / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, value.numpy(), allow_pickle=False)
                records.append({"sample_id": sid, "split": split, "output": relative, "sha256": file_hash(path)})
            run.log(split=split, generated=len(records))
    atomic_json(destination / "manifest.json", {"format": "advpur_references_v1", "profile": config["profile"],
                "source_manifest_sha256": source_hash, "recipe_sha256": digest, "recipe": recipe, "records": records})
    run.record("references", {"path": str(destination), "count": len(records), "recipe_sha256": digest})
    return destination
