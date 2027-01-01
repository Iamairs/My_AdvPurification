"""DDIM with a low noise prediction from the same frozen network."""

import torch
from torch.nn import functional as F


def avg(x, k=7):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def probe(pur, x, z):
    t = torch.ones(len(x), dtype=torch.long, device=x.device)
    state = pur.process.q_sample(2 * x - 1, t, noise=z)
    pred = pur.process.p_mean_variance(pur.noise_model, state, t, clip_denoised=True)["pred_xstart"]
    return ((pred + 1) * 0.5).clamp(0, 1)


def guided(pur, x, noise, delta):
    if pur.steps != 20 or pur.sampler != "ddim" or pur.sampling["ddim_eta"] != 0:
        raise ValueError("Expected DDIM-20")
    top = pur.noise_steps - 1
    grid = torch.linspace(0, top, 20).round().long().flip(0).tolist()
    t = torch.full((len(x),), top, device=x.device, dtype=torch.long)
    state = pur.process.q_sample(2 * x - 1, t, noise=noise)

    def sigma(i):
        alpha = float(pur.process.alphas_cumprod[i])
        return ((1 - alpha) / alpha) ** 0.5

    scale = iter([(sigma(i) / sigma(top)) ** 0.5 for i in grid])

    def shift(pred):
        return pred + 2 * delta * next(scale)

    return ((pur._reverse(state, denoised_fn=shift) + 1) * 0.5).clamp(0, 1)


def retention(value, threshold=40):
    """Fraction pulled back from the full trajectory to the local observation."""
    if threshold <= 0:
        raise ValueError("Expected a positive intensity in 8-bit units")
    return 1 - (1 + (value * (255 / threshold)) ** 4).reciprocal()


def fuse(anchor, wide, threshold=40):
    p = retention(torch.minimum(anchor, wide), threshold)
    return torch.lerp(wide, anchor, p)


def purify(pur, x, noise=None):
    """One direct75_120 U-Net, two probes and twenty reverse evaluations."""
    if pur.noise_steps != 120 or x.ndim != 4 or x.size(1) != 1:
        raise ValueError("Expected level 120, NCHW linear MSTAR")
    z = torch.randn_like(x) if noise is None else noise
    if z.shape != x.shape:
        raise ValueError("Expected one noise field per image")
    b = probe(pur, x, torch.zeros_like(x))
    wide = guided(pur, x, z, probe(pur, x, z) - x)
    return fuse((2 * b - x).clamp(0, 1), wide)
