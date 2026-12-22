"""Local value of restoring a patch, derived from paired examples only when fitting."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .consistency import transformed
from .drift import observed_attention, relative_error, stages
from .routing import allocate, relative, resize
from .spatial import average


def windows(x, grid, seam):
    size = x.size(-1)
    if x.size(-2) != size or size % grid or grid < 2 or not 0 < seam < size // grid:
        raise ValueError("Invalid square grid or seam")
    axis = torch.arange(size, device=x.device, dtype=x.dtype) + 0.5
    knots = torch.arange(1, grid, device=x.device, dtype=x.dtype) * size / grid
    dist = (axis[None, :] - knots[:, None]) / seam + 0.5
    cumulative = 0.5 * (1 + torch.cos(math.pi * dist.clamp(0, 1)))
    basis = torch.diff(
        torch.cat([axis.new_zeros(1, size), cumulative, axis.new_ones(1, size)], dim=0),
        dim=0,
    )
    return (basis[:, None, :, None] * basis[None, :, None, :]).reshape(
        grid * grid, 1, size, size
    )


def normalized(x, eps=1e-6):
    centered = x - x.mean((-2, -1), keepdim=True)
    return (
        centered / (centered.square().mean((-2, -1), keepdim=True) + eps).sqrt()
    ).clamp(-3, 3)


def score(logits, label):
    chosen = F.one_hot(label, logits.size(-1)).bool()
    return logits.gather(1, label[:, None]).flatten() - logits.masked_fill(
        chosen, -torch.inf
    ).amax(1)


@torch.no_grad()
def targets(clf, x, y, labels, grid=8, seam=4, blur=9, tile_batch=4):
    """Offline supervision only. No paired data is needed by the estimator below."""
    if x.shape != y.shape or len(x) != len(labels) or blur % 2 == 0 or tile_batch < 1:
        raise ValueError("Mismatched pairs or invalid intervention")
    x_score = score(clf(x), labels)[:, None]
    y_score = score(clf(y), labels)[:, None]
    smooth = average(x, blur)
    parts = windows(x, grid, seam)
    outputs = []
    for w in parts.split(tile_batch):
        truth = labels.repeat_interleave(len(w))

        def predict(a, b, w=w, truth=truth):
            images = torch.lerp(a[:, None], b[:, None], w).flatten(0, 1)
            logits = clf(images.contiguous(memory_format=torch.channels_last))
            return score(logits, truth).view(len(x), len(w))

        first = predict(y, x) - y_score
        last = x_score - predict(x, y)
        sensitivity = x_score - predict(x, smooth)
        outputs.append(torch.stack([sensitivity, first, last], 1))
    values = torch.cat(outputs, 2).reshape(len(x), 3, grid, grid)
    return {
        "sensitivity": values[:, :1],
        "first": values[:, 1:2],
        "last": values[:, 2:3],
        "benefit": 0.5 * (values[:, 1:2] + values[:, 2:3]),
    }


def local_features(clf, evidence, x, grid=8, strength=0.12):
    """Compute per-cell appearance and transformation consistency on the observation."""
    levels = stages(clf, x)
    h = observed_attention(levels)
    spatial = evidence if isinstance(evidence, dict) else evidence(x)

    def pool(v):
        if v.size(-1) >= grid:
            return F.adaptive_avg_pool2d(v, (grid, grid))
        return resize(v, (grid, grid))

    center = torch.linspace(-1, 1, grid, device=x.device, dtype=x.dtype)
    radius = (center.square() + center[:, None].square())[None, None].expand(
        len(x), 1, -1, -1
    )
    mean = pool(x)
    texture = (pool(x.square()) - mean.square()).clamp_min(1e-6).sqrt()
    peak = F.adaptive_max_pool2d(x, (grid, grid))
    s = [
        radius,
        torch.exp(-4 * radius),
        mean,
        texture,
        peak,
        pool(spatial["scatter"]),
        pool(h),
    ]
    s.extend(pool(v.norm(dim=1, keepdim=True)) for v in levels)
    a = [pool(spatial["support"]), pool(spatial["amplitude"])]
    for series in transformed(x, strength):
        parts = []
        for v in series:
            companion = stages(clf, v)
            parts.append(
                torch.cat(
                    [
                        pool(relative_error(u, z))
                        for u, z in zip(levels, companion, strict=True)
                    ],
                    1,
                )
            )
        a.append(torch.stack(parts).mean(0))
    return normalized(torch.cat(s, 1)), normalized(torch.cat(a, 1)), h


def design(s, a, variant):
    if variant == "structure":
        return s
    if variant == "change":
        return a
    if variant == "additive":
        return torch.cat([s, a], 1)
    if variant == "joint":
        cross = (s[:, :, None] * a[:, None, :]).flatten(1, 2)
        return torch.cat([s, a, normalized(cross)], 1)
    raise ValueError("Unknown patch model")


def fit(s, a, labels, variant, ridge):
    x = design(s, a, variant).movedim(1, -1).flatten(0, 2).double()
    y = normalized(labels).movedim(1, -1).flatten(0, 2).double()
    if len(x) != len(y) or ridge <= 0:
        raise ValueError("Invalid ridge data")
    cov = x.T @ x / len(x)
    cov.diagonal().add_(ridge)
    w = torch.linalg.solve(cov, x.T @ y / len(x))
    if not w.isfinite().all():
        raise ValueError("Invalid patch coefficients")
    return w.T.float().contiguous().unsqueeze(-1).unsqueeze(-1)


def estimate(s, a, variant, weight):
    return F.conv2d(design(s, a, variant), weight)


class BenefitMap(nn.Module):
    def __init__(self, params, grid=8, strength=0.12):
        super().__init__()
        self.variants = tuple(params)
        self.grid = grid
        self.strength = strength
        for k, v in params.items():
            self.register_buffer(k, v)

    def forward(self, x, clf, evidence):
        s, a, h = local_features(clf, evidence, x, self.grid, self.strength)
        maps = {"attention": h}
        for key in self.variants:
            values = estimate(s, a, key, getattr(self, key))
            maps["sensitivity_" + key] = values[:, :1]
            maps["benefit_" + key] = values[:, 1:2]
        return maps


def allocation(score, size):
    return allocate(relative(score), size)


def layouts(maps, size):
    b = maps["benefit_joint"]
    base = maps["benefit_structure"]
    h = maps["attention"]
    r = resize(relative(b), h.shape[-2:])
    full = allocation(b, size)
    scores = {
        "benefit": full,
        "benefit_structure": allocation(base, size),
        "benefit_rotate": full.flip((-2, -1)),
        "sensitivity": allocation(maps["sensitivity_joint"], size),
        "modulated": allocate(h * (0.5 + r), size),
        "modulated_rotate": allocate(h * (0.5 + r.flip((-2, -1))), size),
        "modulated_structure": allocate(
            h * (0.5 + resize(relative(base), h.shape[-2:])), size
        ),
    }
    return scores
