import itertools
from types import SimpleNamespace

import pytest
import torch

from advpur.research.regional.reverse_vp import (
    draws,
    increment,
    interval,
    posterior_reference,
    reverse,
    reverse_step,
    schedule,
)


def toy():
    alpha = torch.cumprod(1 - torch.linspace(0.0001, 0.02, 1000), 0)
    return SimpleNamespace(
        process=SimpleNamespace(num_timesteps=1000, alphas_cumprod=alpha),
        noise_model=lambda s, t: torch.cat([0.2 * s, torch.ones_like(s)], 1),
    )


def test_vp_mesh_and_noise_coupling():
    x = torch.randn(2, 1, 8, 8)
    _, b = draws(x, 180)
    for mode in ["coarse", "tail", "mid", "unit"]:
        mesh = schedule(180, mode)
        assert mesh[-2:] == [1, 0]
        assert set(range(30, 181, 30)).issubset(mesh)
        total = sum(interval(c, p) for c, p in itertools.pairwise(mesh))
        assert total == pytest.approx(0.18 - 1e-5)
        path = sum(increment(b, c, p) for c, p in itertools.pairwise(mesh))
        reference = sum(increment(b, c, c - 1) for c in range(180, 0, -1))
        torch.testing.assert_close(path, reference)
    with pytest.raises(ValueError):
        increment(b, 5, 0)


def test_reverse_uniform_limits_and_spatial_gradients():
    torch.manual_seed(88)
    x = torch.rand(3, 1, 12, 12, requires_grad=True)
    model = toy()
    mesh = schedule(60, "tail")
    path = draws(x, 60)
    v = reverse(model, x, mesh, path)
    u = reverse(model, x, mesh, path, times=torch.full_like(x, 60))
    torch.testing.assert_close(u, v, atol=0, rtol=0)
    a = model.process.alphas_cumprod
    c, p = mesh[:2]
    known = posterior_reference(
        float(a[c - 1]),
        float(a[p - 1]),
        path[0],
        increment(path[1], c, p) / (interval(c, p) ** 0.5),
    )
    v = reverse(model, x, mesh[1:], (known, path[1]))
    u = reverse(model, x, mesh, path, times=torch.full_like(x, p))
    torch.testing.assert_close(u, v)
    t = 1 + 57 * x
    result = reverse(model, x, mesh, path, times=t)
    for g in torch.autograd.grad(result.mean(), (x, t)):
        assert g.isfinite().all() and g.abs().max() > 0


def test_euler_step_and_reference_moments():
    from advpur.methods.diffpure.sde import original_sde_class

    torch.manual_seed(16)
    x = torch.randn(3, 1, 8, 8)
    vp = original_sde_class()(
        model=toy().noise_model, score_type="guided_diffusion", img_shape=(1, 8, 8)
    )
    dw = torch.randn_like(x) * 0.01
    for current in [5, 60, 120, 180]:
        t = torch.full((3,), current / 1000.0)
        f = vp.rvpsde_fn(t, x.flatten(1)).reshape_as(x)
        g = vp.rvpsde_fn(t, x.flatten(1), return_type="diffusion")
        ref = x - 0.001 * f + g[:, None, None, None] * dw
        estimate = reverse_step(x, 0.2 * x, current, current - 1, dw)
        torch.testing.assert_close(estimate, ref, atol=2e-6, rtol=3e-6)
    n1, n2 = torch.randn(2, 100000)
    posterior = posterior_reference(0.71, 0.92, n1, n2)
    assert abs(float(posterior.mean())) < 0.01
    assert abs(float(posterior.std()) - 1) < 0.01


def test_vp_module_explicit_path_and_gradient():
    from advpur.research.regional.vp_policy import SpatialVP

    class Context(torch.nn.Module):
        def forward(self, x):
            return (x.mean((2, 3), keepdim=True) - 0.5, x)

    spec = {"mesh": schedule(60, "coarse"), "high": 45, "delta": 15, "floor": 1}
    x = torch.rand(2, 1, 128, 128, requires_grad=True)
    rnd = draws(x, 60)
    u = SpatialVP(toy(), Context(), spec)
    z, maps = u(x, rnd, return_maps=True)
    torch.testing.assert_close(z, u(x, rnd), rtol=0, atol=0)
    torch.testing.assert_close(
        maps["T"].mean((2, 3)), (1 + 44 * maps["gate"]).flatten(1)
    )
    z.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().max() > 0
    with pytest.raises(ValueError):
        SpatialVP(toy(), Context(), spec, "attention")
    with pytest.raises(ValueError):
        SpatialVP(toy(), Context(), spec, "zone")
