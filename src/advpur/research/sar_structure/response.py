"""Local-contrast supervision and budget-aware correction for grayscale SAR."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def contrast_kernel(image):
    """Center pixel minus the mean of its 24 neighbors. L1 norm is 2."""
    kernel = image.new_full((1, 1, 5, 5), -1 / 24)
    kernel[..., 2, 2] = 1
    return kernel


def scatter_contrast_loss(restored, clean, weights):
    """Match clean-image contrast near label locations. All images use [0,1] units."""
    kernel = contrast_kernel(clean)
    difference = F.conv2d(restored - clean, kernel)
    weights = weights[..., 2:-2, 2:-2]
    weighted = difference.square() * weights
    return weighted.flatten(1).sum(1) / weights.flatten(1).sum(1).clamp_min(1e-6)


class ResponseCorrection(nn.Module):
    """Adjust a purified image towards the observed contrast interval.

    Valid-only convolution avoids artificial borders. Its transpose gives the
    exact image gradient of the quadratic penalty, including during inference.
    """

    def __init__(self, settings):
        super().__init__()
        self.mode = settings["mode"]
        self.epsilon = float(settings["epsilon"])
        self.tau = float(settings["tau"])
        self.step_size = float(settings["step_size"])
        self.iterations = int(settings["iterations"])
        if self.mode not in {"point", "gated_point", "interval"}:
            raise ValueError("Response mode must be point, gated_point or interval")
        if (not math.isfinite(self.epsilon) or not 0 < self.epsilon <= 1
                or not math.isfinite(self.tau) or self.tau <= 0
                or not 0 < self.step_size <= 0.25 or self.iterations < 1):
            raise ValueError("Invalid response correction budget, tau, step size or iterations")

    def forward(self, restored, observed):
        if (observed.shape != restored.shape or observed.ndim != 4
                or observed.shape[1] != 1 or min(observed.shape[-2:]) < 5):
            raise ValueError("Response correction requires same-shaped BCHW grayscale images")
        kernel = contrast_kernel(restored)
        center = F.conv2d(observed, kernel)
        bound = 2 * self.epsilon
        margin = (center - (0 if self.mode == "point" else bound)).clamp_min(0)
        weights = margin / (margin + self.tau)
        radius = bound if self.mode == "interval" else 0
        for _ in range(self.iterations):
            difference = F.conv2d(restored, kernel) - center
            residual = difference - difference.clamp(-radius, radius)
            restored = restored - self.step_size * F.conv_transpose2d(weights * residual, kernel)
        return restored


@torch.no_grad()
def measure_predictions(system, observed, clean, repeats):
    """Measure the same sampled images that the classifier sees."""
    kernel = contrast_kernel(clean)
    responses = F.conv2d(clean, kernel).flatten(1)
    values, indices = responses.topk(min(24, responses.shape[1]), dim=1)

    def error(image):
        local = F.conv2d(image, kernel).flatten(1).gather(1, indices)
        return (local - values).abs().mean(1)

    logits, errors = [], []
    for _ in range(repeats):
        restored = system.purify(observed)
        logits.append(system.classify(restored))
        errors.append(error(restored))
    return torch.stack(logits).mean(0), error(observed), torch.stack(errors).mean(0)
