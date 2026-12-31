"""Bind all stages of this study to the same version of MSTAR Linear."""
from __future__ import annotations

import torch

from ...common.artifacts import file_hash, json_hash
from ...common.config import ROOT, load_config, resolve_path
from ..diffpure.mstar_linear import resources as res

CONFIG = "configs/research/agdm/mstar_linear.yaml"
RECORDS = ROOT/"docs/research/agdm/results"


def configuration():
    cfg = load_config(CONFIG)
    base = res.configuration()
    for k in ("dataset", "classifier", "resources", "diffusion", "linear_retraining"):
        if cfg[k] != base[k]:
            raise ValueError(f"Changed linear resource: {k}")
    return cfg


def folder(cfg):
    return resolve_path(cfg["agdm"]["output"])


def device_for_run():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one available GPU by UUID via CUDA_VISIBLE_DEVICES")
    return torch.device("cuda:0")


def paired_device():
    """Use the same deterministic cuDNN kernels for repeated guidance input gradients."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return device_for_run()


def development(cfg):
    """Read existing registered pairs. Never generate or load test attacks here."""
    data = res.read_chips(cfg)
    plan = cfg["linear_retraining"]
    root = resolve_path(plan["pairs"])
    path = root/"pairs.pt"
    manifest = res.read_json(root/"manifest.json")
    recipe = manifest["recipe"]
    if (file_hash(path) != cfg["agdm"]["pairs_sha256"] or manifest["sha256"] != cfg["agdm"]["pairs_sha256"]
            or recipe["manifest"] != res.MANIFEST or recipe["classifier"] != res.READER
            or recipe["attack"] != plan["attack"] or recipe["profile"] != "benchmark"):
        raise ValueError("Expected the released linear train/val PGD10 pairing")
    for key, chips in data.items():
        for field in ("content_sha256", "sample_ids_sha256", "classes", "dataset_version"):
            if recipe["splits"][key][field] != chips.fingerprint[field]:
                raise ValueError(f"Pairing mismatch: {key}/{field}")
    res.check_pairs(data, recipe, torch.load(path, map_location="cpu", weights_only=True))
    return data


def train_identity(cfg, data):
    return dict(dataset=res.VERSION, manifest=res.MANIFEST, init=res.READER,
                pairs=cfg["agdm"]["pairs_sha256"], settings=cfg["agdm"]["auxiliary"],
                splits={k: dict(n=len(d), ids=json_hash(d.ids), clean=res.tensor_digest([d.clean, d.labels]))
                        for k, d in data.items()})


def auxiliary(cfg, data, device):
    root = folder(cfg)/"auxiliary"
    record = res.read_json(root/"training.json")
    path = root/"best.pt"
    if (record["status"] != "complete" or record["identity"] != train_identity(cfg, data)
            or record["best"]["sha256"] != file_hash(path)):
        raise ValueError("Unverified auxiliary checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["identity"] != record["identity"] or payload["epoch"] != record["best"]["epoch"]:
        raise ValueError("Auxiliary provenance mismatch")
    net, _ = res.frozen_reader(cfg, data, device)
    net.load_state_dict(payload["model"], strict=True)
    return net.eval().requires_grad_(False), record["best"]
