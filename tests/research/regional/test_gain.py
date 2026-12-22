from types import SimpleNamespace

import torch
from torch import nn

from advpur.research.regional.gain import (
    GainPurifier,
    GainRouter,
    contrast,
    fit_effects,
)


def test_effect_sign_and_gate():
    rng = torch.Generator().manual_seed(314)
    f = torch.rand(128, 1, 12, 4, 4, generator=rng).repeat(1, 2, 1, 1, 1)
    f[:, 0, 2] *= 0.1
    f[:, 1, 2] = f[:, 0, 2] + 0.8
    w = torch.randn(128, 1, 4, 4, generator=rng)
    w -= w.mean((-2, -1), keepdim=True)
    y = contrast(f[:, 0, :2], w)
    data = {"features": f, "mask": w, "effects": y}
    router = GainRouter(**fit_effects(data, 1e-6))
    b, c, clean_gate = router(f[:, 0])
    torch.testing.assert_close(
        contrast(torch.cat([b, c], 1), w), y, atol=1e-5, rtol=1e-5
    )
    assert clean_gate.max() < 0.1
    assert router(f[:, 1])[2].min() > 0.9
    routes = router.allocations(f[:, 0], (32, 32), 0.5)
    for v in routes.values():
        assert v.abs().max() <= 1 and v.mean((-2, -1)).abs().max() < 1e-5
    torch.testing.assert_close(
        routes["gain_shift"], routes["gain"].roll((16, 16), (-1, -2))
    )


def test_gain_inference_gradient():
    class Classifier(nn.Module):
        normalize = nn.Identity()
        backbone = SimpleNamespace(
            **{
                key: nn.Identity()
                for key in (
                    "conv1",
                    "bn1",
                    "relu",
                    "maxpool",
                    "layer1",
                    "layer2",
                    "layer3",
                    "layer4",
                )
            }
        )

    class Restorer(nn.Module):
        def forward(self, x):
            return None, nn.functional.avg_pool2d(x, 8)

    process = SimpleNamespace(
        alphas_cumprod=torch.linspace(0.999, 0.5, 240),
        q_sample=lambda x, t, noise: 0.7 * x + 0.3 * noise,
        p_mean_variance=lambda model, x, t, clip_denoised: {"pred_xstart": 0.9 * x},
    )
    prior = SimpleNamespace(
        process=process, noise_model=None, sampler="ddim", sampling={"ddim_eta": 0}
    )
    router = GainRouter(torch.eye(2, 12), torch.tensor([0.2, 0.8]))
    x = torch.rand(1, 1, 128, 128, requires_grad=True)
    for method in ("gain", "gated_attention"):
        model = GainPurifier(prior, Classifier(), Restorer(), router, 1.0, method)
        z, maps = model(x, torch.randn_like(x), return_maps=True)
        for loss in (maps["T"].square().mean(), z.square().mean()):
            grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
            assert grad.isfinite().all() and grad.abs().max() > 0
