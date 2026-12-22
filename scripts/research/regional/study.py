"""Paired resource loading for the regional SAR study."""

import json
import random
from pathlib import Path

import torch
from train import pairs

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.research.regional import Restorer


def model(cfg, seed):
    r = cfg["regional"]
    path = resolve_path(r["output"]) / f"restorer_{seed}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["seed"], payload["pairs"], payload["steps"]) != (
        seed,
        r["pairs_sha256"],
        r["train_steps"],
    ):
        raise ValueError("Wrong training protocol")
    net = Restorer()
    net.load_state_dict(payload["weights"])
    return net.eval().requires_grad_(False).cuda(), file_hash(path)


def data(cfg, split, per_class=None):
    if split not in ("val", "test"):
        raise ValueError("Evaluation requires val or test")
    ds = make_dataset(cfg, split)
    clf, info = load_classifier(
        cfg["paths"]["base_classifier"], "cuda", expected_classes=ds.classes
    )
    if info["sha256"] != cfg["classifier"]["sha256"]:
        raise ValueError("Wrong evaluation classifier")
    protocol = {
        "split": split,
        "classifier": info["sha256"],
        "data": dataset_fingerprint(ds),
        "config": cfg,
    }
    ix = list(range(len(ds)))
    if per_class:
        rng = random.Random(8173)
        groups = [
            [i for i in ix if ds.records[i]["class"] == name] for name in ds.classes
        ]
        ix = [
            i
            for group in zip(*(rng.sample(g, per_class) for g in groups))
            for i in group
        ]
    if split == "test":
        cache = MstarStandardAttackInputs(
            cfg["evaluation"]["standard_mstar_attack_run"], ds, cfg["attacks"], info
        )
        protocol["cache"] = cache.provenance
        x, labels, ids = zip(*(ds[i] for i in ix))
        x, y = torch.stack(x), torch.tensor(labels)
        views = {"clean": x}
        for case in cfg["attacks"]:
            views[case["algorithm"]] = cache.batch(case["name"], x, y, ids)
    else:
        paired = pairs(cfg, split)
        x, v, labels, ids = zip(*(paired[i] for i in ix))
        views = {"clean": torch.stack(x), "pgd10": torch.stack(v)}
        y = torch.tensor(labels)
    protocol["ids"] = ids
    return clf.eval(), views, y, ids, protocol


def record(path: Path, info):
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
