"""One-pass Gaussian denoising with controlled noise level and time conditioning."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import denoiser


def estimate(process, model, x, eps, actual, level):
    """Match signal scaling at the denoiser time, set the observation SNR independently."""
    if not 0 <= actual <= len(process.alphas_cumprod) or not 1 <= level <= len(process.alphas_cumprod):
        raise ValueError("Invalid diffusion level")
    if eps.shape != x.shape:
        raise ValueError("Need one noise tensor per image")
    t = torch.full((len(x),), level-1, dtype=torch.long, device=x.device)
    aq = float(process.alphas_cumprod[actual-1]) if actual else 1.
    at = float(process.alphas_cumprod[level-1])
    ratio = math.sqrt(at/aq*(1-aq)/(1-at))
    state = process.q_sample(2*x-1, t, noise=eps*ratio)
    result = process.p_mean_variance(model, state, t, clip_denoised=True)
    return ((result["pred_xstart"]+1)*.5).clamp(0, 1)


class NoiseEstimator(denoiser.Denoiser):
    """A plain residual CNN, conditioned on noise std. No class or position conditioning."""

    def __init__(self):
        super().__init__()
        self.stem = denoiser.pair(2, 24)

    def forward(self, noisy, sigma):
        z = torch.cat((noisy, sigma.expand_as(noisy)), 1)
        high = self.stem(z)
        mid = self.mid(F.avg_pool2d(high, 2))
        low = self.low(F.avg_pool2d(mid, 2))
        u = self.up(torch.cat((F.interpolate(low, scale_factor=2), mid), 1))
        v = self.top(torch.cat((F.interpolate(u, scale_factor=2), high), 1))
        return self.out(v)

    def clean(self, state, a):
        sigma = (1-a).sqrt()
        estimate = (state-sigma*self(state, sigma))/a.sqrt()
        return ((estimate+1)*.5).clamp(0, 1)
