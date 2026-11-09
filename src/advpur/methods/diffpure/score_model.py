"""Pinned original NCSN++ checkpoint loader (including EMA), no architecture rewrite."""
from __future__ import annotations

import ast
import importlib
import sys
import types

import torch
import yaml
from torch.nn import functional as F

from ...common.config import ROOT, resolve_path
from ...common.artifacts import file_hash


def original_score_modules(ops_backend="native"):
    directory = ROOT / "third_party/diffpure/score_sde"
    name = "score_sde"
    if ops_backend not in {"native", "pytorch_reference"}:
        raise ValueError("Unknown score-sde operation backend")
    if name in sys.modules:
        if getattr(sys.modules[name], "_advpur_ops_backend", None) != ops_backend:
            raise RuntimeError("A different score_sde backend is already loaded; start a fresh process")
    else:
        package = types.ModuleType(name)
        package.__path__ = [str(directory)]
        package._advpur_ops_backend = ops_backend
        sys.modules[name] = package
        if ops_backend == "pytorch_reference":
            # Original CPU reference formulas, explicitly selected for portability.
            op = types.ModuleType(name + ".op")
            op.__path__ = [str(directory / "op")]
            path = directory / "op/upfirdn2d.py"
            tree = ast.parse(path.read_text(encoding="utf-8"))
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "upfirdn2d_native")
            namespace = {"torch": torch, "F": F}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
            native = namespace["upfirdn2d_native"]
            op.upfirdn2d = lambda x,kernel,up=1,down=1,pad=(0,0): native(x,kernel,up,up,down,down,pad[0],pad[1],pad[0],pad[1])
            def fused(x,bias,negative_slope=.2,scale=2**.5):
                return F.leaky_relu(x+bias.reshape(1,-1,*([1]*(x.ndim-2))),negative_slope)*scale
            class FusedLeakyReLU(torch.nn.Module):
                def __init__(self,channel,negative_slope=.2,scale=2**.5):
                    super().__init__();self.bias=torch.nn.Parameter(torch.zeros(channel))
                    self.negative_slope,self.scale=negative_slope,scale
                def forward(self,x):return fused(x,self.bias,self.negative_slope,self.scale)
            op.fused_leaky_relu,op.FusedLeakyReLU = fused,FusedLeakyReLU
            sys.modules[name+".op"] = op
    utils = importlib.import_module(name+".models.utils")
    library = importlib.import_module(name+".sde_lib")
    return utils, library


def namespace(value):
    return types.SimpleNamespace(**{k:namespace(v) if isinstance(v,dict) else v for k,v in value.items()})


def load_score_model(config, device):
    settings = config["diffusion"]["score_sde"]
    utils, library = original_score_modules(settings.get("ops_backend", "native"))
    source = resolve_path(settings.get("config", "third_party/diffpure/configs/cifar10.yml"))
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if settings.get("overrides"):
        if config["profile"] != "smoke":
            raise ValueError("Changing the official score architecture is smoke only in this loader")
        from ...common.config import merge
        raw = merge(raw, settings["overrides"])
    model = utils.create_model(namespace(raw))
    path = config["diffusion"].get("checkpoint")
    info = {"path": None, "sha256": None, "untrained": not bool(path), "backend": "original_score_sde",
            "score_config_sha256": file_hash(source), "score_model_config": raw,
            "ops_backend": settings.get("ops_backend", "native")}
    if path:
        path = resolve_path(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        weights = state["model"]
        if all(key.startswith("module.") for key in weights):
            weights = {key[7:]:value for key,value in weights.items()}
        model.load_state_dict(weights, strict=True)
        ema = importlib.import_module("score_sde.models.ema").ExponentialMovingAverage(model.parameters(), decay=raw["model"]["ema_rate"])
        ema.load_state_dict(state["ema"])
        if len(ema.shadow_params) != len(list(model.parameters())) or any(p.shape != q.shape for p,q in zip(model.parameters(),ema.shadow_params)):
            raise ValueError("Score checkpoint EMA shapes do not match")
        ema.copy_to(model.parameters())
        info.update(path=str(path), sha256=file_hash(path), ema_loaded=True, step=state.get("step"))
    elif not (config["profile"] == "smoke" and config.get("allow_untrained")):
        raise FileNotFoundError("Official score-sde checkpoint_8.pth is required")
    shape = {"image_size": raw["data"]["image_size"], "in_channels": raw["data"]["num_channels"]}
    return model.to(device).eval().requires_grad_(False),info,shape,utils,library
