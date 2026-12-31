"""Use the released linear-amplitude images, existing pairs and audited EMA weights."""
from __future__ import annotations

import copy
import os

import torch

from .....common.artifacts import file_hash, json_hash
from .....common.config import ROOT, load_config, resolve_path
from .....common.models.diffusion import load_diffusion
from .. import inference, resources
from ..resources import read_json, tensor_digest
from ..spatial.protocol import save_csv, sample, subset

CONFIG = "configs/research/diffpure/mstar_linear/local_preconditioning.yaml"
DOC = inference.RECORDS.parent/"local_preconditioning"
RESULTS = DOC/"results"
BASELINE = "direct75_120"
REPORT = inference.RECORDS/"training.json"


def configuration():
    cfg = load_config(CONFIG)
    base = resources.configuration()
    if any(cfg[k] != base[k] for k in base if k != "config_source") or cfg["profile"] != "benchmark":
        raise ValueError("Expected original linear MSTAR resources and training budget")
    return cfg


def folder(cfg):
    return resolve_path(cfg["local_preconditioning"]["output"])


def device():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Select exactly one available physical GPU by UUID")
    torch.set_num_threads(2)
    return torch.device("cuda:0")


def development(cfg):
    """Only train and val. Never create or alter archived adversarial images."""
    data = resources.read_chips(cfg)
    report = read_json(REPORT)
    path = resolve_path(report["pair_file"])
    record = read_json(path.with_name("manifest.json"))
    recipe = record["recipe"]
    if (path.parent != resolve_path(cfg["linear_retraining"]["pairs"])
            or recipe["manifest"] != resources.MANIFEST or recipe["classifier"] != resources.READER
            or recipe["profile"] != "benchmark" or recipe["attack"] != cfg["linear_retraining"]["attack"]
            or not record["sha256"] == report["pairs"] == file_hash(path)):
        raise ValueError("Wrong image pairs, weights, attack, or release")
    for name, chips in data.items():
        for key in ("content_sha256", "sample_ids_sha256", "classes", "dataset_version"):
            if chips.fingerprint[key] != recipe["splits"][name][key]:
                raise ValueError(f"Mismatched split {name}/{key}")
    resources.check_pairs(data, recipe, torch.load(path, map_location="cpu", weights_only=True))
    return data


def pilot(data, cfg):
    opts = cfg["local_preconditioning"]
    val = data["val"]
    return subset(val, sample(val.labels, opts["pilot_seed"], opts["pilot_per_class"]))


def identity(cfg, data):
    report = read_json(REPORT)
    return dict(dataset=resources.VERSION, manifest=resources.MANIFEST, pairs=report["pairs"],
                reader=resources.READER, shared=report["stages"]["shared"]["sha256"],
                baseline=report["stages"][BASELINE]["sha256"],
                splits={s: dict(n=len(d), ids=json_hash(d.ids), content=d.fingerprint["content_sha256"])
                        for s, d in data.items()}, config=file_hash(ROOT/CONFIG), torch=str(torch.__version__))


def audited(cfg, name, target, *, trainable=False):
    report = read_json(REPORT)["stages"][name]
    conf = copy.deepcopy(cfg)
    conf["diffusion"].update(checkpoint=report["path"], use_ema=True)
    model, process, info = load_diffusion(conf, target, trainable=trainable)
    if (info["sha256"] != report["sha256"] or process.num_timesteps != 1000
            or tensor_digest(model.state_dict().values()) != report["ema"]):
        raise ValueError("Existing U-Net no longer matches the registered linear checkpoint")
    return model, process
