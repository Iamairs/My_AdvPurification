"""Shared protocol loading, with separate inference and offline reference paths."""

import json

import torch
from adaptive_screen import setup
from study import model
from train_suspicion import load_suspicion
from train_texture import load_texture

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset
from advpur.research.regional.policies import Evidence
from advpur.research.sar_structure.reference_evaluation import load_relax


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def evidence(cfg):
    _, root = setup(cfg)
    old = resolve_path(cfg["gain"]["output"]) / "router.pt"
    p = torch.load(old, map_location="cpu", weights_only=True)
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    if p["restorer"] != digest or p["classifier"] != cfg["classifier"]["sha256"]:
        raise ValueError("Wrong legacy weights")
    local, calib, local_digest = load_suspicion(cfg)
    texture, texture_digest = load_texture(cfg, cfg["texture"]["seeds"][0])
    fingerprints = {
        "restorer": digest,
        "router": file_hash(old),
        "local": local_digest,
        "texture": texture_digest,
    }
    if read(root / "gates.json")["old_sha256"] != fingerprints["router"]:
        raise ValueError("Changed gate calibration")
    bank = Evidence(net, p["params"]["bounds"], local, calib, texture)
    return bank.eval().requires_grad_(False).cuda(), fingerprints


def references(cfg, split, ids):
    r = cfg["regional_metrics"]
    path = resolve_path(r["test_labels"] if split == "test" else r["training_labels"])
    full = make_dataset(cfg, split)
    labels = load_relax(full, path)
    if split == "test" and labels.manifest.get("usage") != "test_metrics_only":
        raise ValueError("Expected offline test references")
    idx = {rec["output"]: i for i, rec in enumerate(full.records)}
    heat = torch.stack([labels[idx[sid]][1] for sid in ids])
    if (heat.sum((1, 2, 3)) == 0).any():
        raise ValueError("Missing RELAX centers")
    return heat, file_hash(path / "manifest.json")
