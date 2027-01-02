"""Additional EDM mechanics are separate from the VP reference and its time indices."""
import numpy as np
import pytest
import torch
from torch import nn

from advpur.research.mimicdiffusion import native_edm as native, report, statistics


class Shrink(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, sigma, force_fp32):
        self.calls += 1
        return (x / (1+sigma**2)).float()


def test_noise_levels_and_definitions():
    t = native.levels("cpu")
    assert t[0] == pytest.approx(80) and t[-1] == pytest.approx(.002)
    assert (t[1:] < t[:-1]).all()
    assert (native.factor(t,"noise")[1:] > native.factor(t,"noise")[:-1]).all()
    assert (native.factor(t,"signal")[1:] < native.factor(t,"signal")[:-1]).all()
    with pytest.raises(ValueError):
        native.factor(t, "bad")


@pytest.mark.parametrize("mode", ["unconditional", "signal", "noise"])
def test_exact_nfe_and_post_step_window(mode):
    net = Shrink()
    selected = []
    def hook(i, est, x, correction):
        if correction is not None:
            selected.append(i)
    with torch.no_grad():
        result = native.NativeEDM(net, mode)(torch.ones(2,3,32,32), seed=18, callback=hook)
    assert selected == ([] if mode == "unconditional" else list(range(50,81)))
    assert net.calls == 199
    assert result.isfinite().all() and result.min() >= 0 and result.max() <= 1


def test_decomposition_independent_of_repeated_rows():
    orig = np.array([[1,1,1,0],[1,1,0,0],[1,1,1,0],[1,1,0,1]], bool)
    other = orig.copy()
    other[:,1] = False
    other[1:,0] = False
    counts = statistics.bootstrap([0,0,1,1],91,150)
    table = report.partition({"diffpure":{"hit":orig},"other":{"hit":other}}, counts)
    assert table[0]["clean_mean"] == table[0]["extra_mean"] == 0
    assert table[1]["attack_mean"] == -50
    assert table[1]["extra_mean"] == table[1]["clean_mean"] == -25
