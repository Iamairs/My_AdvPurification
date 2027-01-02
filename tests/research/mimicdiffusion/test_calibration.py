"""Validation-only selection policy and standalone PNG/NPY round trips."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from advpur.research.mimicdiffusion import calibration as c


def test_validation_only_strict_improvement():
    scores = [dict(multiplier=k, correct=90, rmse=10+k) for k in c.RATIOS]
    assert c.choose(scores) == 1
    scores[1]["correct"] = scores[4]["correct"] = 91
    assert c.choose(scores) == .25
    scores[4]["rmse"] = scores[1]["rmse"]
    assert c.choose(scores) == 2
    with pytest.raises(ValueError):
        c.choose(scores[1:])
    with pytest.raises(ValueError):
        c.setting(1234)


def entry():
    module_path = Path(__file__).resolve().parents[3]/"scripts/research/mimicdiffusion/purify.py"
    spec = importlib.util.spec_from_file_location("mimic_single_image", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dataset,shape", [("mstar", (1,1,128,128)), ("cifar10", (1,3,32,32))])
def test_io(tmp_path, dataset, shape, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cli = entry()
    x = torch.rand(shape)
    for ext in (".npy", ".png"):
        p = tmp_path / ("test"+ext)
        cli.save(p, x)
        torch.testing.assert_close(cli.read(p, dataset), x, rtol=0, atol=0 if ext == ".npy" else .5/255+1e-7)
        with pytest.raises(FileExistsError):
            cli.save(p, x)
        with pytest.raises(ValueError):
            cli.read(p, "mstar" if dataset == "cifar10" else "cifar10")
    np.save(tmp_path/"bad.npy", np.array([256], dtype=np.int32))
    with pytest.raises(ValueError):
        cli.read(tmp_path/"bad.npy", dataset)
