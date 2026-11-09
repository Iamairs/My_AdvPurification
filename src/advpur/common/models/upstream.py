"""Load pinned upstream packages under private names, avoiding import-name collisions."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
import types
import ast

from ..config import ROOT


def guided_package():
    name = "_advpur_guided_diffusion"
    directory = ROOT / "third_party/shared/guided_diffusion/guided_diffusion"
    if name not in sys.modules:
        if not (directory / "unet.py").is_file():
            raise FileNotFoundError("Pinned guided-diffusion source missing; run scripts/common/fetch_sources.py")
        spec = importlib.util.spec_from_file_location(name, directory / "__init__.py", submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    unet = importlib.import_module(name + ".unet")
    # The legacy autograd checkpoint differentiates frozen parameters and fails
    # during an adaptive attack. Our sampler owns modern, non-reentrant network
    # checkpointing; run inner blocks directly without changing their values.
    def checkpoint_block(function, inputs, parameters, flag):
        return function(*inputs)
    unet.checkpoint = checkpoint_block
    return unet, importlib.import_module(name + ".script_util")


def sar_cam_modules():
    directory = ROOT / "third_party/sar_adp/sar_cam"
    name = "_advpur_sar_cam"
    if name + ".model" in sys.modules:
        return sys.modules[name + ".model"], sys.modules[name + ".loss"]
    if not (directory / "model.py").is_file():
        raise FileNotFoundError("Pinned SAR-CAM source missing; run scripts/common/fetch_sources.py")
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package
    def load(part):
        spec = importlib.util.spec_from_file_location(name + "." + part, directory / (part + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    parts = load("model_parts")
    # Upstream model.py has one legacy absolute import. Scope its alias to loading only.
    previous = sys.modules.get("model_parts")
    try:
        sys.modules["model_parts"] = parts
        model = load("model")
    finally:
        if previous is None:
            sys.modules.pop("model_parts", None)
        else:
            sys.modules["model_parts"] = previous
    return model, load("loss")


def trans_sar_module():
    """Original TransSARV2, omitting only an unused mmcv import (no graph edit)."""
    name = "_advpur_trans_sar"
    if name in sys.modules:
        return sys.modules[name]
    directory = ROOT / "third_party/sar_adp/trans_sar"
    path = directory / "transform_main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # ConvModule is imported but never referenced in the pinned original source.
    if any(isinstance(n, ast.Name) and n.id == "ConvModule" for n in ast.walk(tree)):
        raise RuntimeError("TransSAR now uses ConvModule; install its real dependency")
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "mmcv.cnn")]
    previous = {key: value for key, value in sys.modules.items() if key == "arch" or key.startswith("arch.")}
    try:
        for key in previous:
            del sys.modules[key]
        arch = types.ModuleType("arch")
        arch.__path__ = [str(directory / "arch")]
        sys.modules["arch"] = arch
        module = types.ModuleType(name)
        module.__file__ = str(path)
        exec(compile(tree, str(path), "exec"), module.__dict__)
        sys.modules[name] = module
    finally:
        for key in list(sys.modules):
            if key == "arch" or key.startswith("arch."):
                del sys.modules[key]
        sys.modules.update(previous)
    return module


def autoattack_class():
    directory = ROOT / "third_party/shared/autoattack/autoattack"
    name = "autoattack"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, directory / "__init__.py", submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    elif Path(sys.modules[name].__file__).resolve() != (directory / "__init__.py").resolve():
        raise RuntimeError("Another AutoAttack version is already imported; use the pinned project source")
    return sys.modules[name].AutoAttack
