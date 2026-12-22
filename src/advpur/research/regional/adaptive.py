"""Variable diffusion time with an explicit common noise path for every policy."""

import itertools
import math

import torch

LEARNED_VARIANTS = ("learned", "learned_flat", "learned_rotate")


def innovations(x, grid, generator=None):
    """Initial noise followed by one innovation per non-terminal reverse step."""
    return [
        torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        for _ in grid[:-1]
    ]


def predict(pur, state, tick, mode):
    """Return the clean prediction and optional raw epsilon/variance channels."""
    if mode == "small":
        pred = pur.process.p_mean_variance(
            pur.noise_model, state, tick, clip_denoised=True
        )["pred_xstart"]
        return pred, None
    outputs = []

    def capture(x, t, **kwargs):
        out = pur.noise_model(x, t, **kwargs)
        outputs.append(out)
        return out

    pred = pur.process.p_mean_variance(capture, state, tick, clip_denoised=True)[
        "pred_xstart"
    ]
    if len(outputs) != 1 or outputs[0].size(1) != 2 * state.size(1):
        raise ValueError("Expected epsilon and learned-range variance channels")
    return pred, outputs[0].chunk(2, dim=1)


def ancestral_scale(mode, small, jump_variance, value):
    """Keep the DDPM mean and interpolate coarse step variances in log space."""
    if mode == "small":
        return small
    if mode == "large":
        return math.sqrt(jump_variance)
    if mode in LEARNED_VARIANTS:
        frac = ((value.float() + 1) / 2).clamp(0, 1)
        sigma = torch.exp(
            (1 - frac) * math.log(small) + 0.5 * frac * math.log(jump_variance)
        )
        if mode == "learned_flat":
            # Match the spatial mean variance, not the mean standard deviation.
            return sigma.square().mean((-2, -1), keepdim=True).sqrt()
        if mode == "learned_rotate":
            return sigma.flip((-2, -1))
        return sigma
    raise ValueError("Unknown variance mode")


def sample(pur, x, times, grid, draws, eta, *, start=None, variance="small"):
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
    if variance not in ("small", "large", "euler", *LEARNED_VARIANTS) or (
        variance != "small" and eta != 1
    ):
        raise ValueError("Ancestral and Euler comparisons require eta=1")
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
        pred, channels = predict(pur, state, tick, variance)
        if not previous:
            return ((pred + 1) / 2).clamp(0, 1)
        eps = (state - math.sqrt(alpha) * pred) / math.sqrt(1 - alpha)
        if variance == "euler":
            # Coarse Euler-Maruyama on the native linear VP schedule. Use the
            # discrete model count minus one, and the same terminal x0 as DDIM.
            t = current / 1000
            amount = (0.1 + 19.9 * t) * (current - previous) / 1000
            std = math.sqrt(1 - math.exp(-0.1 * t - 9.95 * t**2))
            state = state + amount * (0.5 * state - channels[0].float() / std)
            state = state + math.sqrt(amount) * draws[k + 1]
        else:
            state = math.sqrt(prev) * pred + scale * eps
            if eta:
                noise_scale = ancestral_scale(
                    variance,
                    sigma,
                    1 - alpha / prev,
                    None if channels is None else channels[1],
                )
                state = state + noise_scale * draws[k + 1]
        eps_ref = next_eps
        if start is None:
            known = process.q_sample(domain, tick - (current - previous), noise=eps_ref)
            gate = ((times - previous) / (current - previous)).clamp(0, 1)
            state = torch.lerp(known, state, gate)
