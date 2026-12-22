from types import SimpleNamespace

import pytest
import torch

from advpur.research.regional.adaptive import (
    LEARNED_VARIANTS,
    ancestral_scale,
    innovations,
    sample,
)
from advpur.research.regional.gates import (
    Gate,
    LocalSuspicion,
    TextureGate,
    calibrate,
    calibrated,
    fit_logistic,
    spectral_features,
)
from advpur.research.regional.routing import allocate, regional_ddim

GRID = [240, 210, 180, 150, 120, 90, 60, 30, 1, 0]


class Process:
    num_timesteps = 240
    alphas_cumprod = torch.linspace(0.999, 0.52, 240)

    def __init__(self):
        self.calls = 0

    def q_sample(self, x, t, noise):
        a = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        return a.sqrt() * x + (1 - a).sqrt() * noise

    def p_mean_variance(self, model, state, t, clip_denoised):
        self.calls += 1
        return {"pred_xstart": model(state)}


def prior():
    return SimpleNamespace(
        process=Process(),
        sampler="ddim",
        sampling={"ddim_eta": 0},
        noise_model=lambda x: 0.85 * x,
    )


@pytest.mark.parametrize("eta", [0, 0.7, 1])
def test_paired_noise_and_uniform_shortcut(eta):
    pur = prior()
    x = torch.rand(4, 1, 16, 16)
    draws = innovations(x, GRID, torch.Generator().manual_seed(17))
    for start in GRID[:-1]:
        t = x.new_tensor(start)
        before = pur.process.calls
        z = sample(pur, x, t, GRID, draws, eta)
        assert pur.process.calls - before == 9
        short = sample(pur, x, t, GRID, draws, eta, start=start)
        torch.testing.assert_close(z, short, rtol=0, atol=0)
    with pytest.raises(ValueError):
        sample(pur, x, t, GRID, draws, eta, start=240)


def test_legacy_and_spatial_gradients():
    x = torch.rand(2, 1, 16, 16, requires_grad=True)
    draws = innovations(x, GRID)
    w = allocate(x, (16, 16))
    t = 180 + 60 * w
    pur = prior()
    z = sample(pur, x, t, GRID, draws, 0)
    old = regional_ddim(pur, x, draws[0], w)
    torch.testing.assert_close(z, old, rtol=0, atol=0)
    z = sample(pur, x, t, GRID, draws, 1.0)
    for g in torch.autograd.grad(z.square().sum(), (x, t)):
        assert g.isfinite().all() and g.abs().max() > 0


def test_global_models_and_calibration():
    x = torch.rand(3, 1, 128, 128, requires_grad=True)
    features = spectral_features(x)
    assert features.shape == (3, 64)
    local = LocalSuspicion()(x)
    assert local.shape == (3, 1, 16, 16)
    tex, ev = TextureGate()(x)
    torch.testing.assert_close(ev.mean((2, 3), keepdim=True), tex)
    for z in (features, local, tex):
        grad = torch.autograd.grad(z.mean(), x)[0]
        assert grad.isfinite().all() and grad.abs().max() > 0
    target = torch.tensor([0.0, 0.0, 1.0, 1.0])
    score = torch.tensor([0.1, 0.15, 0.75, 0.8])
    clf = Gate(**fit_logistic(score[:, None], target))
    assert torch.equal(clf(score[:, None]).flatten() > 0.5, target.bool())
    params = calibrate(score[:2], score[2:])
    assert torch.equal(calibrated(score, params) > 0.5, target.bool())


def test_redistribution_matches_mean_and_shift():
    from advpur.research.regional.policies import times

    x = torch.rand(3, 1, 16, 16, requires_grad=True)
    w = allocate(x, (128, 128))
    gate = torch.tensor([0.01, 0.63, 1.0]).view(-1, 1, 1, 1)
    for high in (60, 150, 180, 210):
        t = times(gate, w, high, 240)
        assert t.min() >= 1 - 1e-5 and t.max() <= 240 + 1e-5
        torch.testing.assert_close(
            t.mean((2, 3), keepdim=True), times(gate, 0.0, high, 240)
        )
        shift = times(gate, w.roll((64, 64), (-2, -1)), high, 240)
        torch.testing.assert_close(t.roll((64, 64), (-2, -1)), shift)
    grad = torch.autograd.grad(t.square().mean(), x)[0]
    assert grad.isfinite().all() and grad.abs().max() > 0
    with pytest.raises(ValueError):
        times(gate, w, 250, 240)


def test_stochastic_variance_and_minimum_time():
    from advpur.research.regional.policies import times

    frac = torch.tensor([-1.0, 0.0, 1.0])
    sigma = ancestral_scale("learned", 0.1, 0.16, frac)
    torch.testing.assert_close(sigma, torch.tensor([0.1, 0.2, 0.4]))
    t = times(torch.tensor([0.0, 0.5, 1.0]), 0.0, 150, 240, floor=60)
    torch.testing.assert_close(t, torch.tensor([60.0, 105.0, 150.0]))
    with pytest.raises(ValueError):
        times(t, 0.0, 150, 240, floor=160)


def test_spatial_variance_controls_preserve_energy_per_image():
    v = torch.linspace(-1.5, 1.5, 90).reshape(3, 1, 5, 6).requires_grad_()
    raw, flat, rotated = [ancestral_scale(k, 0.1, 0.16, v) for k in LEARNED_VARIANTS]
    torch.testing.assert_close(rotated, raw.rot90(2, (-2, -1)), rtol=0, atol=0)
    assert flat.shape == (3, 1, 1, 1)
    for s in (flat, rotated):
        torch.testing.assert_close(
            s.square().mean((-2, -1)), raw.square().mean((-2, -1))
        )
        g = torch.autograd.grad(s.sum(), v)[0]
        assert g.isfinite().all() and g.abs().max() > 0
    assert (flat - raw.mean((-2, -1), keepdim=True)).min() > 0


def test_all_sampling_modes_share_uniform_start():
    class NativeProcess(Process):
        def p_mean_variance(self, model, state, t, clip_denoised):
            self.calls += 1
            eps = model(state, t)[:, :1]
            return {"pred_xstart": (state - 0.1 * eps).clamp(-1, 1)}

    pur = SimpleNamespace(
        process=NativeProcess(),
        noise_model=lambda x, t: torch.cat([0.1 * x, x.tanh()], 1),
    )
    x = torch.rand(2, 1, 8, 8, requires_grad=True)
    draws = innovations(x, GRID)
    for mode in ("small", "large", "euler", *LEARNED_VARIANTS):
        t = x.new_tensor(120.0)
        z = sample(pur, x, t, GRID, draws, 1, variance=mode)
        short = sample(pur, x, t, GRID, draws, 1, variance=mode, start=120)
        torch.testing.assert_close(z, short, rtol=0, atol=0)
        grad = torch.autograd.grad(z.square().mean(), x)[0]
        assert grad.isfinite().all() and grad.abs().max() > 0
    with pytest.raises(ValueError):
        sample(pur, x, t, GRID, draws, 0, variance="large")


def test_nine_call_deployment_timing_gate_and_replay():
    from advpur.research.regional.nine import GridPurifier, diffusion_parameters
    from advpur.research.regional.policies import times

    class Texture(torch.nn.Module):
        def forward(self, x):
            return x.mean((-2, -1), keepdim=True), None

    class Calibration(torch.nn.Module):
        name = "texture"

        def forward(self, x, texture, classifier, reference):
            return (texture(x)[0] + 0.25).sigmoid()

    spec = {"grid": GRID, "eta": 0.0, "high": 150}
    x = torch.rand(2, 1, 128, 128, requires_grad=True)
    pur = prior()
    draws = innovations(x, GRID, torch.Generator().manual_seed(140))
    rule = ["texture", "uniform", "default"]
    with pytest.raises(ValueError, match="calibration"):
        GridPurifier(pur, Texture(), spec, rule)
    net = GridPurifier(pur, Texture(), spec, rule, cue=Calibration())
    z, maps = net(x, draws, return_maps=True)
    assert pur.process.calls == 9
    g = (x.mean((-2, -1), keepdim=True) + 0.25).sigmoid()
    expected = times(g, torch.zeros_like(x), 150, 240)
    torch.testing.assert_close(maps["T"], expected)
    torch.testing.assert_close(z, sample(pur, x, expected, GRID, draws, 0))
    for g in torch.autograd.grad(z.square().mean(), (x, maps["T"], maps["gate"])):
        assert g.isfinite().all() and g.abs().max() > 0
    learned = dict(spec, eta=1.0, variance="learned")
    assert diffusion_parameters("default", learned) == (1.0, "learned")
    assert diffusion_parameters("ddim", learned) == (0.0, "small")
    assert diffusion_parameters("learned_rotate", spec) == (1.0, "learned_rotate")
