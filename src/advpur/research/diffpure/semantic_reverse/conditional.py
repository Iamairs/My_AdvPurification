"""Estimate what a registered observation adds to a local clean-image estimate."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def times(level: int, steps: int = 20) -> list[int]:
    """The project's DDIM grid, as zero-based noise indices in reverse order."""
    if steps < 2 or level < steps:
        raise ValueError("A multi-step trajectory requires level >= steps >= 2")
    return torch.linspace(0, level-1, steps).round().long().flip(0).tolist()


def _pad(image):
    # Keep CUDA input gradients available under deterministic algorithms.
    for dim in (-1, -2):
        image = torch.cat((image.narrow(dim, 1, 1), image, image.narrow(dim, image.size(dim)-2, 1)), dim)
    return image


def blur(image):
    return F.avg_pool2d(_pad(image), 3, 1)


def predictors(state, estimate, alpha):
    """State with its signal scaling removed, and the clipped DDIM clean estimate."""
    return torch.cat(((state/math.sqrt(alpha)+1)*.5, (estimate+1)*.5), 1)


def moment_matrix(features, target):
    """Sufficient statistics of location-shared 3x3 patches, with a bias column."""
    if (features.ndim != 4 or target.shape != features[:, :1].shape
            or min(features.shape[-2:]) < 2):
        raise ValueError("Expected registered grayscale targets and full-frame features")
    patch = F.unfold(_pad(features), kernel_size=3)
    y = target.flatten(2)
    design = torch.cat((torch.ones_like(y), patch, y), dim=1)
    # The matrix has at most a few dozen rows. Accumulate in double precision,
    # including near time zero where state and denoised pixels almost coincide.
    design = design.double()
    return torch.bmm(design, design.transpose(1, 2)).sum(0)


def solve_increment(gram, extra: int, penalty: float = 1e-6):
    """Subtract the regression without the observation. Regularize slopes only."""
    if (gram.ndim != 2 or gram.size(0) != gram.size(1) or gram.size(0) < 29
            or (gram.size(0)-2) % 9 or not 2 <= extra < (gram.size(0)-2)//9
            or penalty < 0 or not torch.isfinite(gram).all() or gram[0, 0] <= 0):
        raise ValueError("Invalid patch moment matrix or observation index")
    g = gram.double()/gram[0, 0]

    def fit(cols):
        xx = g[cols][:, cols]
        reg = torch.eye(len(cols), device=g.device, dtype=g.dtype)*penalty
        reg[0, 0] = 0
        return torch.linalg.solve(xx+reg, g[cols, -1])

    original = list(range(19))
    full = original+list(range(1+extra*9, 1+(extra+1)*9))
    weights = fit(full)
    weights[:19] -= fit(original)
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite regression")
    return weights.float()


def increment(features, observation, weights):
    if (features.ndim != 4 or features.size(1) != 2 or observation.shape != features[:, :1].shape
            or weights.shape != (28,)):
        raise ValueError("Need a 3x3 filter per state, prediction and observation, plus bias")
    value = torch.cat((features, observation), dim=1)
    patch = _pad(value)
    return F.conv2d(patch, weights[1:].reshape(1, 3, 3, 3), weights[:1])


def reverse(purifier, image, noise, level=180, *, adjust=None):
    """Full DDIM with an optional differentiable increment in display-image units.

    Use the original sampling convention, including reconstructing epsilon
    from the clipped clean prediction after every update.
    """
    if (purifier.sampler != "ddim" or purifier.steps != 20 or purifier.rounds != 1
            or purifier.sampling.get("ddim_eta", 0) != 0 or image.shape != noise.shape
            or image.ndim != 4 or image.size(1) != 1):
        raise ValueError("Need grayscale inputs, matched fields and deterministic DDIM-20")
    process = purifier.process
    grid = times(level)
    if grid[0] >= len(process.alphas_cumprod):
        raise ValueError("Invalid starting level")
    first = torch.full((len(image),), grid[0], dtype=torch.long, device=image.device)
    state = process.q_sample(2*image-1, first, noise=noise)
    for k, i in enumerate(grid):
        t = torch.full_like(first, i)
        base = process.p_mean_variance(purifier.noise_model, state, t, clip_denoised=True)["pred_xstart"]
        a = float(process.alphas_cumprod[i])
        if adjust is not None:
            delta = adjust(k, i, predictors(state, base, a))
            if delta.shape != base.shape:
                raise ValueError("Each step needs one increment per image pixel")
            base = (base+2*delta).clamp(-1, 1)
        ap = float(process.alphas_cumprod[grid[k+1]]) if k+1 < len(grid) else 1.
        eps = (state-math.sqrt(a)*base)/math.sqrt(1-a)
        state = math.sqrt(ap)*base+math.sqrt(1-ap)*eps
    return ((state+1)*.5).clamp(0, 1)
