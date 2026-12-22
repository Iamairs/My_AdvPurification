"""Variable diffusion time with an explicit common noise path for every policy."""

import itertools
import math

import torch


def innovations(x, grid, generator=None):
    """Initial noise followed by one innovation per non-terminal reverse step."""
    return [
        torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        for _ in grid[:-1]
    ]


def sample(pur, x, times, grid, draws, eta, *, start=None):
    """DDIM with continuous local release times. Input gradients are retained.

    Inactive regions follow a coupled input-conditioned path, driven by the
    same noise innovations as the reverse sampler. For uniform screens only,
    start can skip earlier fully overridden network calls at a grid point.
    """
    if (
        not 0 <= eta <= 1
        or grid[-2:] not in ([1, 0], (1, 0))
        or any(c <= p for c, p in itertools.pairwise(grid))
        or grid[0] > pur.process.num_timesteps
    ):
        raise ValueError("Invalid DDIM schedule")
    if len(draws) != len(grid) - 1 or any(d.shape != x.shape for d in draws):
        raise ValueError("Noise schedule differs from input")
    if start is not None and (start not in grid[:-1] or not torch.all(times == start)):
        raise ValueError("Only uniform grid times can skip calls")
    domain = x * 2 - 1
    eps_ref = draws[0]
    process = pur.process
    state = None
    for k, (current, previous) in enumerate(itertools.pairwise(grid)):
        alpha = float(process.alphas_cumprod[current - 1])
        if previous:
            prev = float(process.alphas_cumprod[previous - 1])
            sigma = eta * math.sqrt((1 - prev) / (1 - alpha) * (1 - alpha / prev))
            scale = math.sqrt(max(0, 1 - prev - sigma**2))
            if eta:
                next_eps = (scale * eps_ref + sigma * draws[k + 1]) / math.sqrt(
                    1 - prev
                )
            else:
                next_eps = eps_ref
        if start is not None and current > start:
            eps_ref = next_eps
            continue
        tick = torch.full((len(x),), current - 1, dtype=torch.long, device=x.device)
        if state is None:
            state = process.q_sample(domain, tick, noise=eps_ref)
        pred = process.p_mean_variance(
            pur.noise_model, state, tick, clip_denoised=True
        )["pred_xstart"]
        if not previous:
            return ((pred + 1) / 2).clamp(0, 1)
        eps = (state - math.sqrt(alpha) * pred) / math.sqrt(1 - alpha)
        state = math.sqrt(prev) * pred + scale * eps
        if eta:
            state = state + sigma * draws[k + 1]
        eps_ref = next_eps
        if start is None:
            known = process.q_sample(domain, tick - (current - previous), noise=eps_ref)
            gate = ((times - previous) / (current - previous)).clamp(0, 1)
            state = torch.lerp(known, state, gate)
