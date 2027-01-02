"""AAOpt test-time optimization, independently implemented from Eq. 6 and the public defaults."""
from __future__ import annotations

from dataclasses import dataclass
import random

import torch
from torch import nn

from ..aaopt_puriflow.optimization import adam, predict
from .network import corrupt, schedule


@dataclass(frozen=True)
class Recipe:
    steps: int = 20
    lr: float = .1
    weight: float = .25
    t_min: float = .15
    t_max: float = .35
    direction: str = "observed_minus_estimate"
    reference_batch: int = 8
    schedule: str = "uniform"

    def __post_init__(self):
        if (self.steps <= 0 or self.lr <= 0 or self.weight < 0 or self.reference_batch <= 0
                or not 0 <= self.t_min <= self.t_max < 1 or self.direction != "observed_minus_estimate"
                or self.schedule not in ("uniform", "linear") or self.t_max <= 0
                or (self.schedule == "uniform" and self.t_min == 0)):
            raise ValueError("Invalid AAOpt recipe")


class AAOpt(nn.Module):
    """The inner surrogate gradient is analytic. Outer input derivatives include both score models.

    An observed-minus-clean score is reflected for Eq. 6 by negating both its noisy
    argument and prediction. Reflect its noise too, so both modes see identical
    network inputs at a shared iterate. The outer sign of the likelihood term flips.
    """
    MODES = ("public", "paper", "prior", "zero", "zero_paper")

    def __init__(self, denoise, perturbation, spec=Recipe(), mode="public"):
        super().__init__()
        if mode not in self.MODES or (mode in ("public", "paper") and perturbation is None):
            raise ValueError("Invalid mode or missing perturbation network")
        self.denoise = denoise.eval().requires_grad_(False)
        self.perturbation = None if perturbation is None else perturbation.eval().requires_grad_(False)
        self.register_buffer("table", schedule("cpu"))
        self.mode, self.spec = mode, spec

    def forward(self, image, *, seed=None, callback=None, raw=False):
        if image.ndim != 4 or image.size(0) == 0 or image.dtype != torch.float32:
            raise ValueError("Expected FP32 BCHW")
        rng = random if seed is None else random.Random(seed)
        gen = None if seed is None else torch.Generator(device=image.device).manual_seed(seed)
        spec, mode = self.spec, self.mode
        observed = 2*image - 1
        x = observed
        moments = (0., 0., 0)
        # Keep the effective epsilon in Adam invariant when a batch is split for memory.
        n = spec.reference_batch * image[0].numel()
        value = spec.t_max
        for i in range(spec.steps):
            if spec.schedule == "uniform":
                value = rng.uniform(spec.t_min, spec.t_max)
            sigma = torch.tensor(value, device=image.device, dtype=torch.float64)
            if spec.schedule == "linear":
                # Match seq_t=1: decrement after the current evaluation, never call at zero.
                value -= (spec.t_max-spec.t_min)/spec.steps
            z = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
            noisy = x + sigma*z
            x0 = predict(self.denoise, noisy, sigma)
            prior = (noisy-x0)/sigma - z
            noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
            if mode != "prior" and spec.weight:
                times = (torch.ones(len(x), device=x.device)*sigma*1000).long()
                perturbed = corrupt(observed-x, times, noise, self.table)
                if mode.startswith("zero"):
                    epsilon = perturbed / self.table[times, 1].float()[:, None, None, None]
                else:
                    epsilon = predict(self.perturbation, perturbed, times)
                residual = epsilon-noise
                if mode in ("paper", "zero_paper"):
                    residual = -residual
            else:
                residual = torch.zeros_like(prior)
            # Match the two means in the released stop-gradient surrogate. There is
            # no differentiation through either score in the inner update itself.
            grad = prior*(1/n) + residual*(spec.weight/n)
            x, moments = adam(x, grad, moments, spec.lr)
            if callback is not None:
                callback(i, x, prior, residual, sigma)
        result = (x+1)/2
        return result if raw else result.clamp(0, 1)
