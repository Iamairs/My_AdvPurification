"""Check resource isolation, the EDM-to-VP transform and paired diagnostics."""
import io
import pickle

import pytest
import torch
from torch import nn

from advpur.research.mimicdiffusion import edm, experiment, resources as r, sampler, variants


class ConditionalEstimate(nn.Module):
    def forward(self, noisy, sigma, force_fp32):
        self.noisy, self.sigma = noisy, sigma
        assert force_fp32
        return noisy / (1 + sigma[:, None, None, None].square())


def test_equivalent_edm_and_vp_states():
    net = ConditionalEstimate()
    model = sampler.MimicDiffusion(net, 32, 3, edm=True)
    xt = torch.rand(2, 3, 32, 32)
    clean, eps = model.prediction(xt, None, torch.tensor(.6), torch.tensor(.8))
    torch.testing.assert_close(net.noisy, xt/.6)
    torch.testing.assert_close(net.sigma, torch.full((2,), 4/3))
    torch.testing.assert_close(.6 * clean + .8 * eps, xt)


def test_unexpected_pickle_class_rejected():
    with pytest.raises(pickle.UnpicklingError):
        edm.Weights(io.BytesIO(pickle.dumps(RuntimeError("unsupported")))).load()


def test_method_ablation():
    assert r.plan()["test"]["diffpure"] == dict(mstar=120, cifar10=100)
    for dataset in r.DATASETS:
        pub = experiment.public_methods(dataset)
        assert pub["public"] == sampler.Guidance()
        assert set(pub) >= {"public", "diffpure"}
        if dataset == "mstar":
            assert pub["scaled"].rho == sampler.Guidance().rho * 16
        control = variants.controls(dataset)
        assert control["vp_cubic"] == sampler.Guidance(interpolation="bicubic")
        assert control["vp_window"] == sampler.Guidance(first=50, last=80, interpolation="bicubic")
        eq = variants.equation_methods(dataset)
        assert eq["sum"].rule == "sum" and eq["spatial"].rule == "spatial"
        assert ("edm_public" in eq) == (dataset == "cifar10")


def test_public_does_not_need_a_distinct_second_term():
    x = torch.rand(4, 3, 8, 8)
    y = torch.zeros_like(x)
    ra = torch.tensor(.9)
    both = sampler.public_grad(x, y, ra, sampler.Guidance(), None)
    long = sampler.public_grad(x, y, ra, sampler.Guidance(short=False, rho=6000), None)
    short = sampler.public_grad(x, y, ra, sampler.Guidance(long=False, rho=6000), None)
    assert torch.equal(both, long) and torch.equal(both, short)


def test_sign_bound_monitor():
    x = torch.full((1, 1, 2, 2), .5)
    y = x + 8/255
    pred = torch.tensor([[[[.02, -.11], [.01, .09]]]])
    trace = []
    experiment.observe(x, y, trace)(0, pred, pred, None)
    assert trace[0][0, 1:5].tolist() == [.5, .5, 0, 0]
    with pytest.raises(ValueError, match="Sign changed"):
        experiment.observe(x, y + .2, trace)(0, pred, pred, None)
