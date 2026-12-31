"""Continuous local second moments in image units, estimated on train only."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def tiles(x, window, shift=0):
    if x.ndim != 4 or x.shape[1] != 1 or window <= 1 or any(v % window for v in x.shape[2:]):
        raise ValueError("Expected square-divisible grayscale windows")
    if shift:
        x = torch.roll(x, (-shift, -shift), (-2, -1))
    return F.pixel_unshuffle(x, window)


def stats(y, window=8, shift=0):
    patches = tiles(y, window, shift)
    mean = patches.mean(1, keepdim=True)
    # Use a tiny floor for a finite derivative at zero variance.
    scale = ((patches-mean).square().mean(1, keepdim=True)+1e-12).sqrt()
    return mean, scale


def full(z, window, shift=0):
    image = F.interpolate(z, scale_factor=window, mode="nearest")
    return torch.roll(image, (shift, shift), (-2, -1)) if shift else image


def products(x, y, window):
    u, v = tiles(x, window), tiles(y, window)
    m = v.mean(1, keepdim=True)
    u, v = u-m, v-m
    return torch.stack([(u*u).mean(1), (v*v).mean(1), (u*v).mean(1)], -1).reshape(-1, 3)


@torch.no_grad()
def fit(chips, window, bins, *, mixed=True):
    """Quantile knots. Give paired and identity observations exactly 3:1 weight."""
    if chips.observed is None or not all(s.startswith("train/") for s in chips.ids):
        raise ValueError("Use registered training pairs only")
    rows = []
    for x, y in zip(chips.clean.split(64), chips.observed.split(64), strict=True):
        rows.append(products(x, y, window))
        if mixed:
            rows.append(products(x, x, window))
    values = torch.cat(rows).double()
    weights = torch.ones(len(values), dtype=torch.float64)
    if mixed:
        pos = 0
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            weights[pos:pos+len(a)] = 3.
            pos += len(a)+len(b)
    if not 2 <= bins <= len(values)//4:
        raise ValueError("Insufficient examples for moment knots")
    # Equal-number bins, weighted means. The same weights apply to all global moments.
    ordered = values[:, 1].argsort()
    knots = []
    for indices in torch.tensor_split(ordered, bins):
        w = weights[indices, None]
        knots.append((values[indices]*w).sum(0)/w.sum())
    knots = torch.stack(knots)
    if (knots[:, 1].diff() <= 0).any() or (knots[:, 1] <= 0).any():
        raise ValueError("Degenerate empirical scale")
    return dict(window=window, mixed=mixed, knots=knots.tolist(),
                overall=((values*weights[:, None]).sum(0)/weights.sum()).tolist())


def lookup(s, table):
    """Interpolate the slope C/B and unexplained variance A−C²/B, anchoring B to s².

    Anchoring avoids assigning the same variance to a faint edge and a saturated
    return in the top bin. The piecewise-linear weight keeps gradients w.r.t. s.
    """
    a, b, c = table.unbind(1)
    grid = b.sqrt()
    j = torch.searchsorted(grid.contiguous(), s.contiguous()).clamp(1, len(grid)-1)
    frac = ((s-grid[j-1])/(grid[j]-grid[j-1])).clamp(0, 1)

    def interp(v):
        return torch.lerp(v[j-1], v[j], frac)

    return interp(c/b), interp((a-c.square()/b).clamp_min(0))


def coefficients(b, slope, remainder, sigma):
    """Stable form of k=C/(B+v) and r²=A−C²/(B+v), where v=σ²."""
    v = sigma**2
    gain = b/(b+v)
    return slope*gain, (remainder+slope**2*v*gain).clamp_min(1e-12).sqrt()


def maps(s, record, method):
    table = s.new_tensor(record["knots"])
    if method == "paired":
        return (s.square(), *lookup(s, table))
    if method == "global":
        a, b, c = record["overall"]
        return (torch.full_like(s, b), c/b, a-c*c/b)
    if method == "gaussian":
        return s.square(), 1., 0.
    raise ValueError(method)
