"""One frozen classifier, disjoint CIFAR splits and fixed ID-based cohorts."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ....common.artifacts import file_hash, json_hash
from ....common.config import ROOT, load_config, resolve_path
from ....common.data import dataset_fingerprint, make_dataset
from ....common.models.classifier import load_classifier
from ..mstar_linear.resources import tensor_digest

CONFIG = "configs/research/diffpure/cifar10_readout.yaml"
DOC = ROOT / "docs/research/diffpure/cifar10_readout"
MSTAR = DOC.parent / "mstar_linear/cross_attack/results"
PRIMARY = ("pgd_8_255", "fgsm_8_255", "autoattack_8_255")
CACHED = ("pgd_ce_exact", "pgd_margin_exact")
COUNTS = {"train": 45000, "test": 10000}
LIMIT = 8/255


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def code(*files):
    return {Path(f).resolve().relative_to(ROOT).as_posix():
            hashlib.sha256(Path(f).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for f in files}


def config():
    cfg = load_config(CONFIG)
    plan = cfg["cifar_readout"]
    original = load_config("configs/research/diffpure/mstar_linear/retrain.yaml")
    shape = dict(original["diffusion"]["model"], in_channels=3, image_size=32,
                 attention_resolutions=[4, 2], use_fp16=False)
    if (cfg["profile"] != "benchmark" or cfg["dataset"]["type"] != "cifar10"
            or cfg["classifier"]["architecture"] != "cifar_resnet18"
            or plan["rgb_model"] != shape or plan["prior"] != original["linear_retraining"]["shared"]
            or plan["readout"] != original["linear_retraining"]["readout"]
            or (plan["train_count"], plan["probe_count"], plan["test_count"]) != (2334, 500, 200)):
        raise ValueError("Mismatch with the fixed cross-dataset design")
    return cfg


def output(cfg):
    return resolve_path(cfg["cifar_readout"]["output"])


def select(ids, labels, n, salt):
    """Class-interleaved order. Ranking never uses model output or attack success."""
    if len(ids) != len(labels) or len(set(ids)) != len(ids) or not 10 <= n <= len(ids):
        raise ValueError("Unexpected candidate IDs")
    if set(labels) != set(range(10)):
        raise ValueError("Need all ten classes")
    order = []
    for c in range(10):
        group = [i for i, v in enumerate(labels) if v == c]
        group.sort(key=lambda i: hashlib.sha256((salt+ids[i]).encode("utf-8")).digest())
        size = n//10 + int(c < n % 10)
        if len(group) < size:
            raise ValueError("Insufficient candidates")
        order.append(group[:size])
    return [order[i % 10][i // 10] for i in range(n)]


@dataclass
class Samples:
    clean: torch.Tensor
    labels: torch.Tensor
    ids: list[str]
    indices: list[int]
    fingerprint: dict
    digests: list[str]

    def __len__(self):
        return len(self.ids)

    def stamp(self):
        return dict(split=self.fingerprint["split"], manifest=self.fingerprint["manifest_sha256"],
                    data=self.fingerprint["content_sha256"], count=len(self), ids=json_hash(self.ids),
                    images=tensor_digest([self.clean]), labels=tensor_digest([self.labels]))


def samples(cfg, split):
    if split not in COUNTS:
        raise ValueError("Unexpected split")
    ds = make_dataset(cfg, split, full=True)
    fp = dataset_fingerprint(ds)
    if (fp["manifest_sha256"] != cfg["resources"]["manifest_sha256"] or len(ds) != COUNTS[split]
            or fp["gray_representation"] != "rgb" or fp["dataset_version"] != "cifar10_official_v1"):
        raise ValueError("Wrong CIFAR-10 version")
    settings = cfg["cifar_readout"]
    ids = [r["output"] for r in ds.records]
    labels = [ds.class_to_idx[r["class"]] for r in ds.records]
    order = select(ids, labels, settings[split + "_count"], settings["salt"])
    images, classes, keys = zip(*(ds[i] for i in order), strict=True)
    x, y = torch.stack(images), torch.tensor(classes)
    if (x.shape != (len(order), 3, 32, 32) or not x.isfinite().all() or x.min() < 0 or x.max() > 1
            or not torch.equal(y, torch.arange(len(y)) % 10)
            or any(not k.startswith(split+"/") for k in keys)):
        raise ValueError("Incorrect input layout, split or class order")
    return Samples(x, y, list(keys), order, fp, [ds.records[i]["sha256"] for i in order])


def classifier(cfg, data, device):
    spec = cfg["classifier"]
    reader, info = load_classifier(spec["checkpoint"], device, data.fingerprint["classes"],
                                   expected_data=data.fingerprint, settings=spec)
    if (info["sha256"] != cfg["resources"]["classifier_sha256"]
            or info["dataset_manifest_sha256"] != data.fingerprint["manifest_sha256"]
            or info["architecture"] != "cifar_resnet18" or reader.training
            or any(p.requires_grad for p in reader.parameters())):
        raise ValueError("Incorrect classifier or training mode")
    for key in ("mean", "std"):
        torch.testing.assert_close(getattr(reader.normalize, key).flatten().cpu(),
                                   torch.tensor(spec["normalization"][key]), rtol=0, atol=0)
    return reader, info


def only_device():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Choose exactly one visible GPU before running")
    return torch.device("cuda:0")


def inspect():
    cfg = config()
    train, test = (samples(cfg, split) for split in ("train", "test"))
    if set(train.digests) & set(test.digests):
        raise ValueError("Exact duplicates across the selected splits")
    _, info = classifier(cfg, test, "cpu")
    if file_hash(resolve_path(cfg["diffusion"]["checkpoint"])) != cfg["cifar_readout"]["score_sha256"]:
        raise ValueError("Unexpected mirror")
    print("train", train.stamp(), "test", test.stamp(), "classifier", info["sha256"], flush=True)
    print("CIFAR-10 RGB data and checkpoint bindings OK", flush=True)
