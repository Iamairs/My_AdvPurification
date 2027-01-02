"""PuriFlow with the two backends specified by Park et al., ICCV 2025."""
from __future__ import annotations

import random

import torch
from torch import nn

from ..aaopt_puriflow.optimization import adam, predict
from .super_resolution import resize, settings


class ScoreOptO(nn.Module):
    """Iterate on the original-resolution state, differentiating the denoiser MSE."""
    def __init__(self, net, spec=None):
        super().__init__()
        self.net = net.eval().requires_grad_(False)
        self.spec = settings()["iosd"] if spec is None else spec
        if not (self.spec["steps"] > 0 and self.spec["lr"] > 0 and
                0 < self.spec["t_min"] <= self.spec["t_max"]):
            raise ValueError("Invalid ScoreOpt-O settings")

    def forward(self, image, *, seed=None):
        rng = random if seed is None else random.Random(seed)
        gen = None if seed is None else torch.Generator(device=image.device).manual_seed(seed)
        derivative = torch.is_grad_enabled() and image.requires_grad
        moments = (0., 0., 0)
        x = image*2-1
        for _ in range(self.spec["steps"]):
            sigma = torch.tensor(rng.uniform(self.spec["t_min"], self.spec["t_max"]),
                                 dtype=torch.float64, device=x.device)
            eps = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen)
            with torch.enable_grad():
                if not derivative:
                    x = x.detach().requires_grad_(True)
                noisy = x + eps*sigma
                clean = predict(self.net, noisy, sigma) if derivative else self.net(noisy, sigma)
                loss = (clean-x).square().mean()
                grad, = torch.autograd.grad(loss, x, create_graph=derivative)
                x, moments = adam(x, grad, moments, self.spec["lr"])
        return ((x+1)/2).clamp(0, 1)


class PuriFlow(nn.Module):
    """Downsample the super-resolved observation exactly once, before forward diffusion."""
    def __init__(self, sr, backend, down="area"):
        super().__init__()
        self.sr, self.backend, self.down = sr, backend, down

    def forward(self, image, **kwargs):
        init = resize(image, self.sr, down=self.down)
        return self.backend(init, **kwargs).clamp(0, 1)
