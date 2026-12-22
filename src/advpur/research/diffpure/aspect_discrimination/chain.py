"""DDIM with an optional long-wave first-step response and differentiable adapter."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..bias_bands import radial_dct


def last_response(purifier, image, probe):
    """Antithetic first-step long-wave response at t=179 in gray levels."""
    level = 179
    t = torch.full((len(image),), level, dtype=torch.long, device=image.device)
    alpha = torch.as_tensor(purifier.process.alphas_cumprod[level], device=image.device)
    pair = []
    for noise in (probe, -probe):
        state = purifier.process.q_sample(2*image-1, t, noise=noise)
        eps = purifier.noise_model(state, t)[:, :1]
        x0 = .5 + .5 * (state - (1-alpha).sqrt()*eps) / alpha.sqrt()
        pair.append(radial_dct(F.avg_pool2d((image-x0)*255, 4), high=1/8))
    return (pair[0] + pair[1]) / 2


def ddim(purifier, x, noise):
    if (purifier.noise_steps, purifier.steps, purifier.sampler) != (180, 20, "ddim"):
        raise ValueError("Expected recorded 20-step DDIM from index 179")
    t = torch.full((len(x),), 179, dtype=torch.long, device=x.device)
    state = purifier.process.q_sample(2*x-1, t, noise=noise)
    return ((1 + purifier._reverse(state)) / 2).clamp(0, 1)


def subtract(z, q):
    return (z + F.interpolate(-q/255, size=z.shape[-2:], mode="bilinear", align_corners=False)).clamp(0, 1)


class Pipeline(nn.Module):
    def __init__(self, pur, classifier, *, zero=False, adapter=None):
        super().__init__()
        self.pur = pur
        self.classifier = classifier
        self.zero = zero
        self.adapter = adapter

    def forward(self, x):
        # Preserve the noise pairing of the previous study, including its baseline.
        noise, probe = torch.randn_like(x), torch.randn_like(x)
        z = ddim(self.pur, x, noise)
        if self.zero:
            z = subtract(z, last_response(self.pur, x, probe))
        if self.adapter is not None:
            z = self.adapter(z)
        return self.classifier(z)
