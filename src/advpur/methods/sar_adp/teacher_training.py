from __future__ import annotations

from pathlib import Path
import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .references import build_teacher
from ...common.config import resolve_path
from ...common.artifacts import file_hash, json_hash
from ...common.data import make_loader
from ...common.models.upstream import sar_cam_modules
from ...common.training.state import cpu_state, rng_state, restore_rng, validate_resume_config


class DespecklingPairs(Dataset):
    """External clean/noisy paired images or explicitly requested synthetic Gamma noise.

    There is no implicit use of noisy MSTAR as a clean despeckling target.
    """
    def __init__(self, clean_root, noisy_root=None, size=128, looks=1.0, synthetic=False, limit=None):
        self.root = resolve_path(clean_root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"External clean image directory required: {self.root}")
        self.noisy_root = resolve_path(noisy_root) if noisy_root else None
        self.synthetic, self.size, self.looks = synthetic, int(size), float(looks)
        if not synthetic and self.noisy_root is None:
            raise ValueError("Paired teacher training requires noisy_root; synthetic must be explicitly enabled otherwise")
        if self.size < 8 or self.size % 2 or self.looks <= 0:
            raise ValueError("Invalid despeckling image_size/looks")
        self.paths = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
        if limit is not None:
            self.paths = self.paths[:int(limit)]
        if not self.paths:
            raise ValueError("No external clean images found")
        if not synthetic:
            for path in self.paths:
                if not (self.noisy_root / path.relative_to(self.root)).is_file():
                    raise FileNotFoundError(f"Missing noisy pair: {path.relative_to(self.root)}")

    def __len__(self):
        return len(self.paths)

    def _read(self, path):
        with Image.open(path) as image:
            image = image.convert("L").resize((self.size, self.size), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).unsqueeze(0) / 255

    def __getitem__(self, index):
        clean = self._read(self.paths[index])
        if self.synthetic:
            speckle = torch.distributions.Gamma(self.looks, self.looks).sample(clean.shape)
            noisy = (clean * speckle).clamp(0, 1)
        else:
            noisy = self._read(self.noisy_root / self.paths[index].relative_to(self.root))
        return noisy, clean

    def fingerprint(self):
        files = [{"id": str(p.relative_to(self.root)), "clean_sha256": file_hash(p),
                  "noisy_sha256": None if self.synthetic else file_hash(self.noisy_root / p.relative_to(self.root))} for p in self.paths]
        return {"files_sha256": json_hash(files), "count": len(files), "files": files, "synthetic": self.synthetic,
                "size": self.size, "looks": self.looks, "clean_root": str(self.root)}


def train_teacher(config, run, device):
    cfg = config["teacher_training"]
    teacher_settings = config["sar_adp"].get("diffusion_teacher") or config["sar_adp"]["teacher"]
    if teacher_settings["type"] != "sar_cam":
        raise ValueError("Native teacher training implements the pinned official SAR-CAM architecture")
    if not cfg.get("clean_train") or not cfg.get("clean_val"):
        raise FileNotFoundError("teacher_training.clean_train and clean_val must point to external clean images")
    common = {"size": cfg["image_size"], "looks": cfg["looks"], "synthetic": cfg["synthetic"]}
    train = DespecklingPairs(cfg["clean_train"], cfg.get("noisy_train"), limit=cfg.get("train_limit"), **common)
    val = DespecklingPairs(cfg["clean_val"], cfg.get("noisy_val"), limit=cfg.get("val_limit"), **common)
    train_fingerprint, val_fingerprint = train.fingerprint(), val.fingerprint()
    if set(r["clean_sha256"] for r in train_fingerprint["files"]) & set(r["clean_sha256"] for r in val_fingerprint["files"]):
        raise ValueError("Clean teacher train/validation images overlap by content")
    run.record("teacher_data_train", train_fingerprint)
    run.record("teacher_data_val", val_fingerprint)
    model, info = build_teacher(config, device, trainable=True, settings=teacher_settings)
    run.record("teacher_initialization", info)
    _, losses = sar_cam_modules()
    tv_loss = losses.TVLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    start, best = 0, float("inf")
    if cfg.get("resume"):
        saved = torch.load(resolve_path(cfg["resume"]), map_location="cpu", weights_only=True)
        validate_resume_config(saved, config, ["teacher_training", "sar_adp"])
        if saved["training_data_sha256"] != train_fingerprint["files_sha256"]:
            raise ValueError("Teacher resume data changed")
        if saved.get("validation_data_sha256") != val_fingerprint["files_sha256"]:
            raise ValueError("Teacher resume validation data changed")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = int(saved["epoch"]), float(saved["best_validation_mse"])
        restore_rng(saved["rng"])
    if int(cfg["epochs"]) <= start:
        raise ValueError("Teacher epochs must exceed resumed epoch")
    loader_cfg = {"batch_size": int(cfg["batch_size"]), "workers": 0}
    for epoch in range(start + 1, int(cfg["epochs"]) + 1):
        model.train()
        total, count = 0.0, 0
        for noisy, clean in make_loader(train, loader_cfg, shuffle=True, generator=torch.Generator().manual_seed(config["seed"] + epoch)):
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(noisy)
            # Official modified despeckling-gain + TV, with only an epsilon stability guard.
            loss = torch.log10(F.mse_loss(output, clean).clamp_min(1e-12) / F.mse_loss(noisy, clean).clamp_min(1e-12)) + float(cfg["lambda_tv"]) * tv_loss(output)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SAR-CAM loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(noisy)
            count += len(noisy)
        model.eval()
        validation, number = 0.0, 0
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(config["seed"] + 753)
            for noisy, clean in make_loader(val, loader_cfg, generator=torch.Generator().manual_seed(753)):
                noisy, clean = noisy.to(device), clean.to(device)
                validation += float(F.mse_loss(model(noisy), clean, reduction="sum"))
                number += clean.numel()
        validation /= number
        improved = validation < best
        best = min(best, validation)
        run.log(epoch=epoch, train_loss=total/count, validation_mse=validation)
        saved = {"format": "advpur_teacher_v1", "method": "sar_adp", "profile": config["profile"], "run_id": run.id,
                 "state_dict": cpu_state(model), "channels": teacher_settings["channels"],
                 "input_space": teacher_settings.get("input_space", "display"),
                 "epoch": epoch, "best_validation_mse": best, "optimizer": optimizer.state_dict(),
                 "training_config": config, "training_data_sha256": train_fingerprint["files_sha256"],
                 "validation_data_sha256": val_fingerprint["files_sha256"], "rng": rng_state()}
        if improved:
            run.checkpoint("best", saved)
        run.checkpoint("last", saved)
    run.record("training_result", {"best_validation_mse": best, "epochs": int(cfg["epochs"])})
