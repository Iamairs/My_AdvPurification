from types import SimpleNamespace

import torch

from advpur.research.regional import Restorer, energy
from advpur.research.regional.routing import (
    RegionalPurifier,
    allocate,
    joint_priority,
    regional_ddim,
    relative,
    routes,
    structure,
)


def test_rules_and_budget():
    a = torch.tensor([0.0, 0.0, 1.0, 1.0])
    s = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert (joint_priority(s, a).diff() > 0).all()
    assert allocate(torch.ones(1, 1, 16, 16), (128, 128)).count_nonzero() == 0
    field = torch.rand(3, 1, 16, 16)
    for w in routes(field, field.flip(2), field.flip(3), (128, 128)).values():
        assert w.abs().max() <= 1
        assert w.mean((-1, -2)).abs().max() < 2e-6


def test_location_and_coherence():
    d = torch.zeros(1, 1, 128, 128)
    d[..., 0:8, 0:8] = 8 / 255
    d[..., 8:16, 0:8:2] = 8 / 255
    d[..., 8:16, 1:8:2] = -8 / 255
    a = energy(d)
    assert a[0, 0, 0, 0] == 1 and a[0, 0, 1, 0] < 1e-5


class Process:
    alphas_cumprod = torch.linspace(0.999, 0.5, 240)

    def q_sample(self, x, t, noise):
        a = self.alphas_cumprod[t][:, None, None, None]
        return a.sqrt() * x + (1 - a).sqrt() * noise

    def p_mean_variance(self, model, x, t, clip_denoised):
        self.states[int(t[0])] = x
        return {"pred_xstart": model(x)}


def test_uniform_release_and_input_gradients():
    p = Process()
    p.states = {}
    prior = SimpleNamespace(
        process=p,
        sampler="ddim",
        sampling={"ddim_eta": 0},
        noise_model=lambda x: 0.75 * x,
    )
    x = torch.rand(1, 1, 128, 128, requires_grad=True)
    noise = torch.randn_like(x)
    regional_ddim(prior, x, noise, torch.zeros_like(x))
    assert len(p.states) == 9
    expected = p.q_sample(2 * x - 1, torch.tensor([179]), noise)
    torch.testing.assert_close(p.states[179], expected)
    net = Restorer().eval().requires_grad_(False)
    for backbone in (None, prior):
        f = RegionalPurifier(net, backbone)
        z, maps = f(x, noise if backbone else None, return_maps=True)
        assert z.min() >= 0 and z.max() <= 1
        (grad,) = torch.autograd.grad(z.square().mean(), x)
        assert grad.isfinite().all() and grad.abs().max() > 0
        with torch.no_grad():
            _, a = net(x)
            w = allocate(joint_priority(structure(x), relative(a)), x.shape[-2:])
            torch.testing.assert_close(
                maps["T"], 180 + 60 * w if backbone else 0.7 + 0.3 * w
            )
