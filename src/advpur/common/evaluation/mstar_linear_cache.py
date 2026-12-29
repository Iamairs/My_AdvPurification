"""Read the released MSTAR_Linear_Adv test tensors in place, preserving float32 and original IDs."""
from __future__ import annotations

import copy
import csv
import json

import numpy as np
import torch

from ..artifacts import file_hash, json_hash
from ..config import resolve_path

SUMS = "5662313cc901b122ca6b439f3fc103f1e58c4838165592eaf0ae27fc944aefdb"


def _check_images(images, original, scores, attack):
    if (images.shape != original.shape or images.dtype != np.float32 or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError("Invalid cached image pixels")
    delta = (images-original).reshape(len(images), -1)
    linf = np.abs(delta).max(1)
    l2 = np.sqrt((delta*delta).sum(1))
    if (not np.allclose(linf, scores["linf"], rtol=0, atol=1e-7)
            or not np.allclose(l2, scores["l2"], rtol=2e-5, atol=1e-6)
            or (attack["norm"].lower() == "linf" and linf.max() > attack["epsilon"]+2e-6)):
        raise ValueError("Cached image differs from the recorded perturbation or budget")


class LinearArchive:
    """Use the project test manifest to bind package row numbers to PNG paths."""

    def __init__(self, root, data):
        if data.split != "test" or data.gray_representation != "linear_amplitude":
            raise ValueError("Linear attack inputs are for the linear test split only")
        self.root = resolve_path(root)
        index = self.root/"SHA256SUMS.txt"
        if file_hash(index) != SUMS:
            raise ValueError("Unexpected MSTAR_Linear_Adv release or changed checksums")
        self.hashes = {}
        for line in index.read_text(encoding="utf-8").splitlines():
            digest, filename = line.split("  ", 1)
            self.hashes[filename] = digest
        self.checked = set()
        self.manifest = json.loads(self.checked_file("manifest.json").read_text(encoding="utf-8"))
        info = self.manifest
        if (info["format_version"] != 1 or info["dataset_version"] != data.dataset_version
                or info["dataset_manifest_sha256"] != data.manifest_sha256 or info["class_names"] != data.classes
                or info["num_clean"] != data.full_count or info["representation"] != "linear_amplitude"):
            raise ValueError("Linear cache and configured MSTAR release differ")
        with self.checked_file("clean/samples.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.ids = [row["png_path"] for row in rows]
        self.index = {sid: i for i, sid in enumerate(self.ids)}
        self.labels = np.load(self.checked_file("clean/labels.npy"), allow_pickle=False)
        self.clean = np.load(self.checked_file("clean/images.npy"), mmap_mode="r", allow_pickle=False)
        if (len(self.ids) != data.full_count or len(self.index) != len(self.ids)
                or self.labels.shape != (len(rows),) or self.clean.dtype != np.float32
                or self.clean.shape != (len(rows), 1, 128, 128)):
            raise ValueError("Invalid clean test array or duplicate sample IDs")
        for r in data.records:
            i = self.index[r["output"]]
            row = rows[i]
            if (int(row["sample_id"]) != i or row["png_sha256"] != r["png_sha256"]
                    or row["class_name"] != r["class"] or self.labels[i] != data.class_to_idx[r["class"]]
                    or self.labels[i] != int(row["label"])):
                raise ValueError(f"Linear test image or label mismatch at {i}")
        with np.load(self.checked_file("clean/split.npz"), allow_pickle=False) as split:
            self.evaluation = split["evaluation_ids"]
            if (len(self.evaluation) != 1925 or len(split["calibration_ids"]) != 500 or
                    not np.array_equal(np.sort(np.r_[self.evaluation, split["calibration_ids"]]),
                                       np.arange(len(self.ids)))):
                raise ValueError("Invalid evaluation and calibration split")
        self.groups = {item["directory"]: item for item in info["groups"]}

    def checked_file(self, filename):
        path = (self.root/filename).resolve()
        if not path.is_relative_to(self.root) or filename not in self.hashes:
            raise ValueError(f"Unknown linear cache file {filename}")
        if filename not in self.checked:
            if file_hash(path) != self.hashes[filename]:
                raise ValueError(f"Corrupt MSTAR_Linear_Adv file {filename}")
            self.checked.add(filename)
        return path

    def subset(self, data):
        """Explicitly restrict all routes to the CW/DeepFool cohort, retaining manifest order."""
        keep = {self.ids[i] for i in self.evaluation}
        result = copy.copy(data)
        result.records = [r for r in data.records if r["output"] in keep]
        if not result.records:
            raise ValueError("Empty intersection with the evaluation IDs")
        result.ids_sha256 = json_hash([r["output"] for r in result.records])
        result.content_sha256 = json_hash([dict(id=r["output"], sha256=r["png_sha256"]) for r in result.records])
        return result

    def group(self, key, classifier_sha256):
        row = self.groups[key]
        if row["checkpoint_sha256"] != classifier_sha256:
            raise ValueError(f"Wrong attack source classifier for {key}")
        meta = json.loads(self.checked_file(key+"/metadata.json").read_text(encoding="utf-8"))
        if (any(meta[k] != v for k, v in row.items()) or meta["attack_scope"] != "classifier"
                or meta["dataset_manifest_sha256"] != self.manifest["dataset_manifest_sha256"]
                or meta["dataset_version"] != self.manifest["dataset_version"]
                or meta["adv_sha256"] != self.hashes[key+"/adv_images.npy"]
                or meta["scores_sha256"] != self.hashes[key+"/scores.npz"]):
            raise ValueError(f"Invalid linear attack metadata for {key}")
        adv = np.load(self.checked_file(key+"/adv_images.npy"), mmap_mode="r", allow_pickle=False)
        with np.load(self.checked_file(key+"/scores.npz"), allow_pickle=False) as f:
            scores = {k: f[k] for k in f.files}
        ids = scores["sample_ids"]
        expected = self.evaluation if meta["attack"]["norm"].lower() == "l2" else np.arange(len(self.ids))
        if (not np.array_equal(ids, expected) or not np.array_equal(scores["labels"], self.labels[ids])
                or adv.dtype != np.float32 or adv.shape != (len(ids), 1, 128, 128)
                or list(adv.shape) != meta["shape"] or meta["count"] != len(ids)):
            raise ValueError(f"Invalid sample order, labels or shape in {key}")
        return LinearGroup(self, meta, adv, scores)


class LinearGroup:
    def __init__(self, archive, metadata, images, scores):
        self.archive, self.metadata, self.images, self.scores = archive, metadata, images, scores
        self.rows = {archive.ids[i]: j for j, i in enumerate(scores["sample_ids"])}

    def fetch(self, ids):
        """Gather by project sample path, even when the source used a different row order."""
        positions = [self.rows[sid] for sid in ids]
        scores = {key: values[positions] for key, values in self.scores.items()}
        clean = self.archive.clean[scores["sample_ids"]]
        adv = self.images[positions]
        _check_images(adv, clean, scores, self.metadata["attack"])
        return clean, adv, scores

    def batch(self, images, labels, ids):
        clean, adv, scores = self.fetch(ids)
        if (not torch.equal(torch.from_numpy(clean).to(images), images)
                or not torch.equal(torch.from_numpy(scores["labels"]).to(labels), labels)):
            raise ValueError("Linear cached inputs do not match this clean batch")
        return torch.from_numpy(adv).to(images)


class LinearTransferInputs:
    def __init__(self, archive, data, cases, classifier_info):
        if not cases:
            raise ValueError("Expected at least one linear attack group")
        self.groups = {}
        provenance = {}
        for case in cases:
            key = case["cache_group"]
            group = archive.group(key, classifier_info["sha256"])
            attack = group.metadata["attack"]
            if (case.get("target") != "classifier" or case["algorithm"] != attack["name"]
                    or case["norm"].lower() != attack["norm"].lower()
                    or case.get("epsilon") != attack.get("epsilon")
                    or any(case[k] != attack.get(k) for k in ("steps", "version", "step_size", "random_start") if k in case)):
                raise ValueError(f"Configured attack differs from {key}")
            if any(r["output"] not in group.rows for r in data.records):
                raise ValueError("Select evaluation.linear_evaluation_ids for the 1925-sample L2 cohort")
            self.groups[case["name"]] = group
            provenance[case["name"]] = dict(group=key, attack=attack, sha256=group.metadata["adv_sha256"])
        self.provenance = dict(format="MSTAR_Linear_Adv", checksums_sha256=SUMS, path=str(archive.root),
                               classifier_sha256=classifier_info["sha256"], cases=provenance,
                               scope="fixed classifier transfer", count=len(data), split="test")

    def batch(self, name, images, labels, ids):
        return self.groups[name].batch(images, labels, ids)
