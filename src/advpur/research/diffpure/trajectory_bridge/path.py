"""Shared signal convention for supervised bridge training and DDIM sampling."""
from __future__ import annotations

import math
import torch

from ..semantic_reverse.paired_path import Schedule

GROUPS = ("clean", "direct", "direct75", "bridge", "bridge75", "roll75")


def observations(clean, disturbed, group):
    if (group not in GROUPS or clean.shape != disturbed.shape or clean.ndim != 4
            or clean.size(1) != 1 or not len(clean) or len(clean) % 4):
        raise ValueError("A batch of registered grayscale quartets is required")
    if group == "clean":
        return clean
    if group.endswith("75"):
        n = len(clean)//4
        return torch.cat((disturbed[:-n], clean[-n:]))
    return disturbed


def grid_draws(n, steps, batch, seed, ticks=20):
    """Cover every time twice per cycle, once per source of training states."""
    if n < batch or steps <= 0 or steps % (2*ticks) or batch < 4 or batch % 4:
        raise ValueError("Training must contain complete paired time cycles")
    rng = torch.Generator().manual_seed(seed)
    ids = torch.cat([torch.randperm(n, generator=rng) for _ in range(math.ceil(steps*batch/n))])
    order = torch.cat([torch.randperm(2*ticks, generator=rng) for _ in range(steps//(2*ticks))])
    return ids[:steps*batch].view(steps, batch), order % ticks, order >= ticks


def forward_pair(schedule, clean, observed, field, k, *, direct=False):
    """ADBM quadratic bridge, or the direct paired forward observation.

    The noise target includes the real perturbation in [-1,1] coordinates.
    """
    if clean.shape != observed.shape or clean.shape != field.shape:
        raise ValueError("Training images and noise must correspond")
    a, b = schedule.ab[schedule.grid[k]]
    ratio = b/a
    w = 1. if direct else (ratio/schedule.sigma)**2
    target = field+(2*w/ratio)*(observed-clean)
    return a*(2*clean-1)+b*target, target


def to_clean_target(schedule, clean, state, k):
    """Regression target for the actual, possibly off-bridge, noisy state."""
    a, b = schedule.ab[schedule.grid[k]]
    return (state-a*(clean*2-1))/b


def clock(state, index):
    return torch.full((len(state),), index, device=state.device, dtype=torch.long)


@torch.no_grad()
def training_pair(predict, schedule: Schedule, group, clean, disturbed, field, k, use_roll):
    """Roll out the current student without exposing its clean target to the prefix."""
    observed = observations(clean, disturbed, group)
    if not 0 <= k < len(schedule.grid):
        raise ValueError("Invalid training time")
    if group == "roll75" and use_roll:
        z = schedule.start(observed, field)
        for j, index in enumerate(schedule.grid[:k]):
            z, _ = schedule.advance(z, predict(z, clock(z, index))[:, :1], j)
        target = to_clean_target(schedule, clean, z, k)
    else:
        z, target = forward_pair(schedule, clean, observed, field, k, direct=group.startswith("direct"))
    return z, clock(z, schedule.grid[k]), target


def reverse(predict, schedule: Schedule, image, field, *, paired=True, adjust=None, record=None):
    """DDIM-20. Both branches share a semantic displacement in image units.

    The callback receives the current clipped x0 estimate averaged over signs.
    Recompute the implied noise after any edit, as in the original DDIM.
    """
    z = schedule.start(image, field)
    if paired:
        z = torch.cat((z, schedule.start(image, -field)))
    for k, index in enumerate(schedule.grid):
        eps = predict(z, clock(z, index))[:, :1]
        nxt, x0 = schedule.advance(z, eps, k)
        view = (x0+1)*.5
        mean = .5*sum(view.chunk(2)) if paired else view
        if record is not None:
            record(k, z, mean)
        if adjust is not None:
            changed = adjust(k, mean)
            if changed is not None:
                if changed.shape != mean.shape:
                    raise ValueError("Correction must match the grayscale prediction")
                shift = 2*(changed-mean)
                if paired:
                    shift = torch.cat((shift, shift))
                x0 = (x0+shift).clamp(-1, 1)
                a, b = schedule.ab[index]
                ap, bp = schedule.ab[schedule.grid[k+1]] if k+1 < len(schedule.grid) else (1., 0.)
                nxt = ap*x0+bp*((z-a*x0)/b)
        z = nxt
    result = ((z+1)*.5).clamp(0, 1)
    return .5*sum(result.chunk(2)) if paired else result
