"""Dataset-specific resource checks for the two separate replications."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import yaml

from ...common.artifacts import file_hash
from ...common.config import ROOT, load_config, resolve_path

DOC = ROOT/"docs/research/divide_conquer"
CONFIG = ROOT/"configs/research/divide_conquer"


def settings(name):
    return yaml.safe_load((CONFIG/f"{name}.yaml").read_text(encoding="utf-8"))


def device():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one available physical device by GPU UUID")
    torch.set_num_threads(2)
    return torch.device("cuda:0")


def source(repo, filename):
    cfg = settings("cifar10")
    directory = cfg[{"Purification": "reference", "RobustBench": "robustbench"}[repo]]
    path = resolve_path(directory)/filename
    manifest = json.loads((DOC/"sources"/f"{repo}.json").read_text(encoding="utf-8"))
    contents = path.read_text(encoding="utf-8")
    if hashlib.sha256(contents.encode("utf-8")).hexdigest() != manifest["sha256_lf"][filename]:
        raise ValueError(f"{filename} differs from the pinned {repo} revision")
    return contents


def cifar_data(cfg):
    from torchvision.datasets import CIFAR10
    data = CIFAR10(resolve_path(cfg["dataset"]), train=False, download=False)
    indices = np.random.RandomState(cfg["data_seed"]).choice(len(data), cfg["count"], replace=False)
    x = torch.from_numpy(data.data).permute(0, 3, 1, 2).contiguous().float()/255.
    y = torch.as_tensor(data.targets, dtype=torch.long)
    return x, y, torch.from_numpy(indices).long()


def cifar_models(cfg, dev):
    from safetensors.torch import load_file
    from ...methods.diffpure.score_model import load_score_model
    path = resolve_path(cfg["classifier"])
    if file_hash(path) != cfg["classifier_sha256"]:
        raise ValueError("Unexpected WRN-28-10 parameters")
    wrn = ModuleType("rb_wrn")
    rb = "robustbench/model_zoo/architectures/wide_resnet.py"
    exec(compile(source("RobustBench", rb), rb, "exec"), vars(wrn))
    reader = wrn.WideResNet(depth=28, widen_factor=10)
    reader.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    net, info, shape, _, _ = load_score_model(load_config(cfg["diffusion_config"]), dev)
    if (info["sha256"] != cfg["diffusion_sha256"] or not info["ema_loaded"] or
            shape != {"image_size": 32, "in_channels": 3} or
            info["score_model_config"] != yaml.safe_load(source("Purification", "diffusion_configs/cifar10.yml"))):
        raise ValueError("Unexpected NCSN++ weights or architecture")
    return reader.eval().requires_grad_(False).to(dev), net


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def code_hashes(*filenames):
    return {Path(name).name: hashlib.sha256(Path(name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name in filenames}
