"""Offline context probes from equal-area corners or central patches of one chip."""

import math

import torch
from torch.nn import functional as F


def patches(x, k):
    if x.ndim != 4 or x.shape[1:] != (1, 128, 128) or not 8 <= k <= 32:
        raise ValueError("Expected 128px grayscale chips with disjoint patches")
    return {
        key: torch.stack(
            [x[:, 0, i : i + k, j : j + k] for i in coords for j in coords], 1
        )
        for key, coords in (("corner", (0, 128 - k)), ("center", (64 - k, 64)))
    }


def describe(x):
    """Use only intensity and local pixel relationships, no model or identity."""
    k = x.shape[-1]
    if x.shape[-2] != k or k < 8:
        raise ValueError("Expected square patches")
    dims = (-2, -1)
    mu = x.mean(dims, keepdim=True)
    sd = ((x - mu).square().mean(dims, keepdim=True) + 1e-8).sqrt()
    z = (x - mu) / sd
    levels = torch.stack(
        [mu[..., 0, 0], sd[..., 0, 0], x.amin(dims), x.amax(dims)], -1
    ).mean(1)
    terms = [z.pow(3).mean(dims), z.pow(4).mean(dims)]
    for h in range(1, 5):
        for u, v in [
            (z[..., :-h, :], z[..., h:, :]),
            (z[..., :, :-h], z[..., :, h:]),
            (z[..., :-h, :-h], z[..., h:, h:]),
            (z[..., :-h, h:], z[..., h:, :-h]),
        ]:
            terms.append((u * v).mean(dims))
    w = torch.hann_window(k, periodic=False, device=z.device, dtype=z.dtype)
    spec = torch.fft.fft2(z * (w[:, None] * w)).abs().square().flatten(-2)
    axis = torch.fft.fftfreq(k, device=z.device, dtype=z.dtype)
    radius = torch.sqrt(axis[:, None].square() + axis.square()).flatten()
    idx = (12 * math.sqrt(2) * radius).long().clamp_max(11)
    spectrum = spec @ F.one_hot(idx, 12).to(z)
    relative = ((spectrum + 1e-8) / (spectrum.sum(-1, keepdim=True) + 12e-8)).log()
    normalized = torch.cat((torch.stack(terms, -1), relative), -1).mean(1)
    return {
        "levels": levels,
        "standardized": normalized,
        "full": torch.cat([levels, normalized], 1),
    }


def fit(x, labels, penalty):
    x = x.double()
    if not torch.isfinite(x).all() or len(labels) != len(x) or penalty <= 0:
        raise ValueError("Invalid training values")
    mean = x.mean(0)
    sd = x.std(0, correction=0).clamp_min(1e-6)
    x = (x - mean) / sd
    k = int(labels.max()) + 1
    if labels.min() < 0 or labels.unique().numel() != k:
        raise ValueError("Incomplete classes")
    coef = torch.zeros(
        x.size(1) + 1, k, dtype=x.dtype, device=x.device, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [coef],
        max_iter=180,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
    )

    def closure():
        opt.zero_grad()
        logits = x @ coef[:-1] + coef[-1]
        loss = (
            F.cross_entropy(logits, labels) + 0.5 * penalty * coef[:-1].square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    if not coef.isfinite().all():
        raise ValueError("Failed context fit")
    return mean, sd, coef.detach()


def predict(x, params):
    mean, sd, coef = params
    return ((x.double() - mean) / sd @ coef[:-1] + coef[-1]).argmax(1)


def center_mask(x, radius, transition):
    if not 0 < transition < radius < x.size(-1) / 2:
        raise ValueError("Invalid context mask")
    h = torch.arange(x.size(-1), device=x.device, dtype=x.dtype) - (x.size(-1) - 1) / 2
    d = (h[:, None].square() + h.square()).sqrt()
    blend = ((d - radius) / transition + 0.5).clamp(0, 1)
    return 0.5 + 0.5 * torch.cos(math.pi * blend)


def corner_mask(x, patch, transition):
    """Weight of the retained source, with a raised-cosine seam inside each corner."""
    if not 0 < transition < patch <= 32:
        raise ValueError("Invalid corner blend")
    idx = torch.arange(x.size(-1), dtype=x.dtype, device=x.device)
    edge = torch.minimum(idx, x.size(-1) - 1 - idx)
    outer = ((patch - edge - 0.5) / transition).clamp(0, 1)
    w = (1 - torch.cos(math.pi * outer)) / 2
    return 1 - w[:, None] * w


def donors(labels, azimuth):
    """Nearest angle from each class, excluding the source image. Offline only."""
    if (
        labels.ndim != 1
        or labels.shape != azimuth.shape
        or not azimuth.isfinite().all()
    ):
        raise ValueError("Expected finite angles for every label")
    idx = torch.arange(len(labels), device=labels.device)
    order = []
    for label in labels.unique(sorted=True):
        use = idx[labels == label]
        if len(use) < 2:
            raise ValueError("Expected at least two examples per identity")
        delta = ((azimuth[:, None] - azimuth[use][None, :] + 180) % 360 - 180).abs()
        delta[idx[:, None] == use[None, :]] = float("inf")
        order.append(use[delta.argmin(1)])
    return torch.stack(order, 1)
