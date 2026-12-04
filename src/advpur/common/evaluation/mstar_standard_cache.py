"""Read the cached images exported by My_AdvDetect mstar-standard-attacks."""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from ..artifacts import file_hash
from ..config import resolve_path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class MstarStandardAttackInputs:
    def __init__(self, path, data, cases, classifier_info):
        self.path = resolve_path(path).resolve()
        metadata_path = self.path / "metadata.json"
        inputs_path = self.path / "inputs.json"
        metadata, inputs = _read(metadata_path), _read(inputs_path)
        if metadata.get("command") != "mstar-standard-attacks" or metadata.get("status") != "complete":
            raise ValueError("Expected a completed My_AdvDetect standard attack run")
        if (inputs["split"] != data.split or inputs["class_names"] != data.classes or
                inputs["conversion_manifest_sha256"] != data.manifest_sha256):
            raise ValueError("Standard attack cache data split, classes or conversion manifest differs")
        conversion = _read(data.manifest_path)
        expected = {record["output"]: record for record in conversion["records"] if record["model_split"] == data.split}
        self.indices = {}
        self.labels = {}
        for index, sample in enumerate(inputs["samples"]):
            sid = sample["path"]
            record = expected.get(sid)
            if (sample["id"] != index or sid in self.indices or record is None or
                    sample["label"] != data.class_to_idx[record["class"]] or
                    sample["png_sha256"] != record["png_sha256"]):
                raise ValueError(f"Standard attack cache has invalid sample identity: {sid}")
            self.indices[sid] = index
            self.labels[sid] = sample["label"]
        if self.indices.keys() != expected.keys() or not cases:
            raise ValueError("Expected complete cache coverage and at least one configured attack")

        self.arrays, self.epsilon = {}, {}
        groups = {}
        for case in cases:
            group = case["cache_group"]
            directory = (self.path / group).resolve()
            if not directory.is_relative_to(self.path) or case.get("target") != "classifier":
                raise ValueError("Standard attack cache requires classifier transfer cases under its run directory")
            manifest_path = directory / "manifest.json"
            manifest = _read(manifest_path)
            attack = manifest["attack"]
            epsilon = float(case["epsilon"])
            if (manifest["checkpoint_sha256"] != classifier_info["sha256"] or
                    manifest["architecture"] != classifier_info["architecture"] or
                    attack["name"] != case["algorithm"] or case["norm"] != "linf" or
                    attack["norm"].lower() != "linf" or not math.isclose(float(attack["epsilon"]), epsilon)):
                raise ValueError(f"Classifier, attack or epsilon differs from the cache manifest: {group}")
            for key in ("version", "steps", "step_size", "random_start"):
                if key in case and case[key] != attack.get(key):
                    raise ValueError(f"Standard attack cache differs at {group}.{key}")
            image_path = directory / "adv_images.npy"
            digest = file_hash(image_path)
            if digest != manifest["adv_sha256"]:
                raise ValueError(f"Standard attack image file differs from its manifest: {image_path}")
            array = np.load(image_path, mmap_mode="r", allow_pickle=False)
            shape = (len(expected), data.channels, data.expected_size, data.expected_size)
            if array.shape != shape or list(shape) != manifest["shape"] or array.dtype != np.float32:
                raise ValueError(f"Unexpected standard attack cache shape or dtype: {image_path}")
            name = case["name"]
            self.arrays[name], self.epsilon[name] = array, epsilon
            groups[name] = {"group": group, "attack": attack, "adv_sha256": digest,
                            "manifest_sha256": file_hash(manifest_path)}
        self.provenance = {
            "format": "my_advdetect_mstar_standard_attacks", "path": str(self.path), "run_id": metadata["run_id"],
            "split": data.split, "count": len(self.indices), "metadata_sha256": file_hash(metadata_path),
            "inputs_sha256": file_hash(inputs_path), "classifier_sha256": classifier_info["sha256"],
            "cases": groups, "scope": "Fixed classifier transfer inputs",
        }

    def batch(self, name, images, labels, ids):
        if [self.labels[sid] for sid in ids] != labels.cpu().tolist():
            raise ValueError("Cached and evaluation batch labels differ")
        rows = self.arrays[name][[self.indices[sid] for sid in ids]]
        adversarial = torch.from_numpy(rows).to(images)
        if (adversarial.shape != images.shape or not torch.isfinite(adversarial).all() or
                adversarial.min() < 0 or adversarial.max() > 1 or
                (adversarial - images).abs().max() > self.epsilon[name] + 2e-6):
            raise ValueError(f"Invalid pixels or perturbation budget in standard attack cache: {name}")
        return adversarial
