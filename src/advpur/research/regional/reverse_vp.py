"""Explicit VP reverse Euler comparison with coupled Brownian paths."""

import itertools
import math

import torch

TERMINAL = 1e-5
INTERVAL = 1 / 1000


def schedule(steps, mode):
    """From steps down to 1, and finally to epsilon. All values are counts."""
    if not 1 <= steps < 1000:
        raise ValueError("Invalid starting time")
    grid = [steps]
    while grid[-1] > 1:
        t = grid[-1]
        if mode == "coarse":
            width = 15 if t > 15 else (5 if t > 5 else 2)
        elif mode == "tail":
            width = (
                15 if t > 60 else 10 if t > 30 else 5 if t > 10 else 2 if t > 4 else 1
            )
        elif mode == "mid":
            width = 5 if t > 30 else 2 if t > 10 else 1
        elif mode == "unit":
            width = 1
        else:
            raise ValueError("Unknown VP step grid")
        grid.append(max(1, t - width))
    return [*grid, 0]


def draws(x, steps, initial=None, brownian=None):
    """Independent initial noise and standardized increments on a 1/1000 clock."""
    initial = torch.randn(x.shape, generator=initial, device=x.device, dtype=x.dtype)
    innovations = torch.randn(
        (steps, *x.shape), generator=brownian, device=x.device, dtype=x.dtype
    )
    return initial, innovations


def interval(current, previous):
    return (current - previous) * INTERVAL - (TERMINAL if not previous else 0)


def increment(noise, current, previous):
    """Add increments by their physical time bin, including the shorter last bin."""
    if not 0 <= previous < current <= len(noise):
        raise ValueError("Brownian stream is too short")
    if previous == 0:
        if current != 1:
            raise ValueError("Expected a final unit time bin")
        return noise[0] * math.sqrt(INTERVAL - TERMINAL)
    if current == previous + 1:
        return noise[previous] * math.sqrt(INTERVAL)
    return noise[previous:current].sum(dim=0) * math.sqrt(INTERVAL)


def coefficients(current):
    t = current * INTERVAL
    beta = 0.1 + 19.9 * t
    std = math.sqrt(-math.expm1(-0.1 * t - 9.95 * t * t))
    return beta, std


def reverse_step(state, eps, current, previous, dw):
    beta, std = coefficients(current)
    amount = interval(current, previous) * beta
    return state + amount * (0.5 * state - eps / std) + math.sqrt(beta) * dw


def posterior_reference(alpha, prev, prior_noise, innovation):
    """Noise coordinate of q(x_previous | x_current, observation)."""
    rho = math.sqrt(alpha / prev * (1 - prev) / (1 - alpha))
    return rho * prior_noise + math.sqrt(max(0, 1 - rho * rho)) * innovation


def reverse(pur, x, grid, randomness, *, times=None, clip=True):
    """If times is None start every pixel at grid[0]. No RNG is used internally."""
    if grid[-2:] not in ([1, 0], (1, 0)) or any(
        c <= p for c, p in itertools.pairwise(grid)
    ):
        raise ValueError("Invalid VP grid")
    initial, brownian = randomness
    if (
        pur.process.num_timesteps != 1000
        or x.shape != initial.shape
        or brownian.shape[1:] != x.shape
        or len(brownian) < grid[0]
        or grid[0] >= 1000
    ):
        raise ValueError("Incompatible model or explicit VP path")
    domain = 2 * x - 1
    known = initial
    a = float(pur.process.alphas_cumprod[grid[0] - 1])
    state = math.sqrt(a) * domain + math.sqrt(1 - a) * initial
    for current, previous in itertools.pairwise(grid):
        tick = torch.full((len(x),), current, dtype=torch.long, device=x.device)
        eps = pur.noise_model(state, tick)[:, : x.size(1)].float()
        dw = increment(brownian, current, previous)
        state = reverse_step(state, eps, current, previous, dw)
        if times is not None and previous:
            prev = float(pur.process.alphas_cumprod[previous - 1])
            known = posterior_reference(
                a, prev, known, dw / math.sqrt(interval(current, previous))
            )
            ref = math.sqrt(prev) * domain + math.sqrt(1 - prev) * known
            released = ((times - previous) / (current - previous)).clamp(0, 1)
            state = torch.lerp(ref, state, released)
            a = prev
    z = (state + 1) / 2
    return z.clamp(0, 1) if clip else z
