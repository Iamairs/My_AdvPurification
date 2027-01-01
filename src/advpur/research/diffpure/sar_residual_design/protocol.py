"""Frozen resources and random fields. Never create or update any attacks."""

import torch

from ....common.artifacts import file_hash, json_hash
from ....common.config import ROOT, load_config, resolve_path
from ....common.models.diffusion import load_diffusion
from ..mstar_linear import inference, readout, resources
from ..mstar_linear.cross_attack import protocol as cp
from ..mstar_linear.spatial import protocol as spatial

DOC = ROOT / "docs/research/diffpure/sar_residual_design"
CONFIG = "configs/research/diffpure/sar_residual_design/linear.yaml"
WEIGHT = "d645d3ea0608b7c14ad3182edbd63b567c4a5d3576231b512e2784e9e1e7949a"
PAIRS = "0991f95957a6f822b87959e6e1a26c7265c5342c0c66e1145b046c66deadfe4b"
read = resources.read_json
save_csv = spatial.save_csv


def setup():
    cfg = load_config(CONFIG)
    plan = cfg.pop("residual")
    base = resources.configuration()
    if dict(cfg, config_source=base["config_source"]) != base or cfg["profile"] != "benchmark":
        raise ValueError("Expected the audited linear MSTAR training configuration")
    return cfg, plan, resolve_path(plan["output"])


def report():
    rec = read(inference.RECORDS / "training.json")
    stage = rec["stages"]["direct75_120"]
    if (rec["version"] != resources.VERSION or rec["manifest"] != resources.MANIFEST
            or stage["sha256"] != WEIGHT or stage["step"] != 4000 or rec["pairs"] != PAIRS
            or rec["classifiers"]["resnet18"] != resources.READER):
        raise ValueError("Unregistered dataset, paired model or reader")
    return rec


def development(cfg):
    path = resolve_path(report()["pair_file"])
    manifest = read(path.with_name("manifest.json"))
    recipe = manifest["recipe"]
    data = resources.read_chips(cfg)
    if (recipe["manifest"] != resources.MANIFEST or recipe["classifier"] != resources.READER
            or recipe["attack"] != cfg["linear_retraining"]["attack"]
            or recipe["profile"] != cfg["profile"]
            or recipe["splits"] != {k: v.fingerprint for k, v in data.items()}
            or not manifest["sha256"] == PAIRS == file_hash(path)):
        raise ValueError("Unexpected paired training or validation archive")
    resources.check_pairs(data, recipe, torch.load(path, map_location="cpu", weights_only=True))
    return data


def diffusion(cfg, device, name="direct75_120"):
    stage = report()["stages"][name]
    params = dict(cfg["diffusion"], checkpoint=stage["path"], use_ema=True)
    net, process, info = load_diffusion(dict(cfg, diffusion=params), device)
    if info["sha256"] != stage["sha256"] or net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Wrong or unfrozen prior")
    return readout.sampler(net, process, cfg, 120)


def noise(chips, seed):
    # CPU stream tied to the full split, invariant to evaluation batch size and device.
    return torch.randn(chips.clean.shape, generator=torch.Generator().manual_seed(seed))


def identity(chips, seed, batch):
    return dict(version=resources.VERSION, manifest=resources.MANIFEST, pairs=PAIRS,
                model=WEIGHT, reader=resources.READER, ids=json_hash(chips.ids),
                seed=seed, batch=batch, arithmetic="strict_fp32", torch=str(torch.__version__))


def scores(reader, images, batch=64):
    return torch.cat([reader(x) for x in images.split(batch)])


def only_device():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one free physical card via CUDA_VISIBLE_DEVICES")
    return torch.device("cuda:0")
