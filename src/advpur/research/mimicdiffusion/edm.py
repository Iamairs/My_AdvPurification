"""CIFAR-10 unconditional EDM. Use the official training network class, never bundled Python code."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import importlib
import io
import pickle
import subprocess
import sys

import numpy as np
import torch

try:
    from numpy._core.multiarray import scalar as numpy_scalar
except ImportError:  # NumPy 1.x
    from numpy.core.multiarray import scalar as numpy_scalar

from ...common.artifacts import file_hash
from ...common.config import resolve_path
from . import resources as r

WEIGHT = "4d5dcc1f1d0d41c8934ad21626eeddbdc0460182becf9fc059a0631b1eedb4da"


def restore_layer(metadata):
    """Read serialized layer state only. Architecture comes from the pinned, local EDM module."""
    state = metadata["state"]
    if "_modules" not in state:
        return None  # Neither the stored loss nor the training augmenter is required.
    module = torch.nn.Module()
    module.__setstate__(state)
    return module


def storage_from_bytes(payload):
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class Weights(pickle.Unpickler):
    """Narrow allow-list for this one digest-checked NVIDIA EMA pickle."""
    def find_class(self, module, name):
        permitted = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch_utils.persistence", "_reconstruct_persistent_obj"): restore_layer,
            ("torch.storage", "_load_from_bytes"): storage_from_bytes,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
            ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
            ("torch.nn.modules.container", "ModuleDict"): torch.nn.ModuleDict,
            ("numpy.core.multiarray", "scalar"): numpy_scalar,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in permitted:
            raise pickle.UnpicklingError("Unexpected EDM payload")
        return permitted[module, name]


@contextmanager
def source(spec):
    directory = resolve_path(spec["source"])
    def git(*args):
        return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()
    if git("rev-parse", "HEAD") != spec["commit"] or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use the pinned, unmodified NVlabs/edm repository")
    sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module("training.networks")
        if resolve_path(module.__file__) != directory / "training/networks.py":
            raise ValueError("Ambiguous EDM import")
        yield module
    finally:
        sys.path.pop(0)


def load(device):
    spec = r.plan()["edm"]
    path = resolve_path(spec["checkpoint"])
    if spec["sha256"] != WEIGHT or file_hash(path) != WEIGHT:
        raise ValueError("Wrong NVIDIA EDM checkpoint")
    with path.open("rb") as stream:
        state = Weights(stream).load()["ema"]
    args = state._init_kwargs
    if (args["img_resolution"], args["img_channels"], args["label_dim"], args["model_type"]) != (32, 3, 0, "SongUNet"):
        raise ValueError("Expected unconditional CIFAR-10 EDM")
    with source(spec) as module:
        net = module.EDMPrecond(**args)
    net.load_state_dict(state.state_dict(), strict=True)
    if any(getattr(v, "fused_resample", False) and getattr(v, "up", False) for v in net.modules()):
        raise ValueError("Checkpoint uses a resampling path revised upstream")
    net = net.eval().requires_grad_(False).to(device)
    return net, dict(commit=spec["commit"], sha256=WEIGHT, tensors=r.digest(net.state_dict().values()),
                     parameters=sum(v.numel() for v in net.parameters()), sigma_data=net.sigma_data,
                     architecture=args["model_type"])
