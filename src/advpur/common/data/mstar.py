from __future__ import annotations

from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from ..artifacts import file_hash, json_hash
from ..config import resolve_path


class MstarDataset(Dataset):
    """Stable IDs from the existing conversion manifest, never directory enumeration order."""
    def __init__(self, root: str | Path, split: str, limit: int | None = None, expected_size: int = 128):
        self.root = resolve_path(root)
        self.split = split
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split}")
        self.manifest_path = self.root / "conversion_manifest.json"
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = file_hash(self.manifest_path)
        self.dataset_version = manifest.get("dataset_version")
        self.gray_representation = manifest.get("gray_representation", "log_amplitude" if "display_clip_db" in manifest else "unspecified")
        self.decoder_layout = manifest.get("decoder_layout")
        self.classes = manifest["class_names"]
        self.class_to_idx = manifest["class_to_index"]
        self.expected_size = expected_size
        self.channels = 1
        self.records = sorted([r for r in manifest["records"] if r["model_split"] == split], key=lambda r: r["output"])
        ids = [r["output"] for r in self.records]
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError(f"Empty/duplicate manifest records for {split}")
        for r in self.records:
            p = (self.root / r["output"]).resolve()
            if not p.is_relative_to(self.root) or not p.is_file():
                raise ValueError(f"Invalid/missing image {p}")
            if r["class"] not in self.class_to_idx:
                raise ValueError(f"Unknown class: {r['class']}")
        self.full_count = len(self.records)
        if limit is not None:
            if int(limit) <= 0:
                raise ValueError("limit must be positive or null")
            # Deterministic class-balanced subset, rather than first class only.
            groups = [[r for r in self.records if r["class"] == c] for c in self.classes]
            self.records = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:int(limit)]
        self.ids_sha256 = json_hash([r["output"] for r in self.records])
        content = []
        for record in self.records:
            digest = file_hash(self.root / record["output"])
            if record.get("png_sha256") and record["png_sha256"] != digest:
                raise ValueError(f"PNG differs from conversion manifest: {record['output']}")
            content.append({"id": record["output"], "sha256": digest})
        self.content_sha256 = json_hash(content)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["output"]) as image:
            if image.mode != "L" or image.size != (self.expected_size, self.expected_size):
                raise ValueError(f"Unexpected image representation: {record['output']} {image.mode} {image.size}")
            array = np.asarray(image, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(array).unsqueeze(0), self.class_to_idx[record["class"]], record["output"]


class PairedDataset(Dataset):
    def __init__(self, original: MstarDataset, derived_root: str | Path):
        self.original = original
        self.root = resolve_path(derived_root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("source_manifest_sha256") != original.manifest_sha256:
            raise ValueError("Derived images were generated from a different source manifest")
        self.records = {r["sample_id"]: r for r in self.manifest["records"]}
        if len(self.records) != len(self.manifest["records"]):
            raise ValueError("Duplicate derived sample IDs")
        for record in original.records:
            if record["output"] not in self.records:
                raise ValueError(f"Missing paired reference {record['output']}")
            path = (self.root / self.records[record["output"]]["output"]).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError(f"Invalid derived file: {path}")
            recorded_hash = self.records[record["output"]].get("sha256")
            if recorded_hash and file_hash(path) != recorded_hash:
                raise ValueError(f"Derived reference content changed: {path}")

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index):
        x, label, sid = self.original[index]
        path = self.root / self.records[sid]["output"]
        if path.suffix == ".npy":
            y = torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
        else:
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB" if self.original.channels == 3 else "L"), dtype=np.float32).copy()
                y = torch.from_numpy(array.transpose(2, 0, 1) if array.ndim == 3 else array[None]) / 255.0
        if y.shape != x.shape or not torch.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise ValueError(f"Invalid reference tensor: {sid}")
        return x, y, label, sid


def make_loader(dataset: Dataset, config: dict, shuffle: bool = False, generator=None):
    return DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=shuffle,
                      num_workers=int(config.get("workers", 0)), pin_memory=bool(config.get("pin_memory", False)),
                      generator=generator, drop_last=False)


def dataset_fingerprint(dataset: MstarDataset) -> dict:
    return {"root": str(dataset.root), "split": dataset.split, "classes": dataset.classes,
            "count": len(dataset), "full_count": dataset.full_count, "sample_ids_sha256": dataset.ids_sha256, "content_sha256": dataset.content_sha256,
            "manifest_sha256": dataset.manifest_sha256, "representation": "uint8_rgb_[0,1]" if dataset.channels == 3 else "existing_uint8_grayscale_[0,1]",
            "dataset_version": dataset.dataset_version, "gray_representation": dataset.gray_representation,
            "decoder_layout": dataset.decoder_layout, "channels": dataset.channels, "image_size": dataset.expected_size}


def validate_dataset_config(dataset: MstarDataset, config: dict) -> None:
    expected = config.get("resources", {}).get("manifest_sha256")
    if expected and dataset.manifest_sha256 != expected:
        raise ValueError("Dataset manifest differs from pinned resource; old/v2/v3 artifacts cannot be mixed")
    version = config.get("dataset", {}).get("version")
    if version and dataset.dataset_version != version:
        raise ValueError(f"Expected dataset {version}, got {dataset.dataset_version}")
