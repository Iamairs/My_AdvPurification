"""Residual diffusion restoration split by certified local brightness relations."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .observation_constraints import certified_bounds, relation_coefficients


def decompose(image: torch.Tensor):
    """Reversible 2x2 Haar-like decomposition into one mean and three contrasts."""
    mean, details = relation_coefficients(image)
    return mean, details.squeeze(2)


def reconstruct(mean: torch.Tensor, details: torch.Tensor):
    if mean.ndim != 4 or details.ndim != 4 or details.shape[1] != 3:
        raise ValueError("Expected BCHW means and three contrast channels")
    if mean.shape[0] != details.shape[0] or mean.shape[-2:] != details.shape[-2:]:
        raise ValueError("Mean and detail coefficient grids differ")
    a, b, c = details.unbind(1)
    out = torch.empty(mean.shape[0], 1, mean.shape[-2]*2, mean.shape[-1]*2,
                      device=mean.device, dtype=mean.dtype)
    out[..., 0::2, 0::2] = (mean[:, 0] + .5*(a+b+c)).unsqueeze(1)
    out[..., 0::2, 1::2] = (mean[:, 0] + .5*(-a+b-c)).unsqueeze(1)
    out[..., 1::2, 0::2] = (mean[:, 0] + .5*(a-b-c)).unsqueeze(1)
    out[..., 1::2, 1::2] = (mean[:, 0] + .5*(-a-b+c)).unsqueeze(1)
    return out


def conditions(observed: torch.Tensor, epsilon: float, mean_correction: torch.Tensor):
    mean, details = decompose(observed)
    _, lower, upper = certified_bounds(observed, epsilon)
    lower, upper = lower.squeeze(2), upper.squeeze(2)
    known = ((lower > 0) | (upper < 0)).to(observed.dtype)
    return {"mean": mean, "details": details, "lower": lower, "upper": upper, "epsilon": epsilon,
            "known": known, "mean_correction": mean_correction}


def masks(cond: dict, assignment: str):
    known = cond["known"] > 0
    uncertain, certain = ~known, known
    if assignment in {"uncertain_then_certain", "regression"}:
        return uncertain.to(cond["details"].dtype), certain.to(cond["details"].dtype)
    if assignment == "certain_then_uncertain":
        return certain.to(cond["details"].dtype), uncertain.to(cond["details"].dtype)
    if assignment == "single":
        return torch.ones_like(cond["details"]), torch.zeros_like(cond["details"])
    if assignment == "disconnected":
        return uncertain.to(cond["details"].dtype), certain.to(cond["details"].dtype)
    if assignment == "magnitude":
        count = known.flatten(2).sum(-1, keepdim=True)
        strength = cond["details"].abs().flatten(2)
        order = strength.argsort(dim=-1, stable=True)
        rank = torch.empty_like(order)
        rank.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).view(1, 1, -1).expand_as(order))
        selected = (rank >= (order.shape[-1] - count)).view_as(known)
        second = selected.to(cond["details"].dtype)
        return 1 - second, second
    raise ValueError(f"Unknown staged assignment: {assignment}")


def cosine_alpha_bar(steps: int, device, dtype=torch.float32):
    if steps < 2:
        raise ValueError("Diffusion requires at least two timesteps")
    t = torch.linspace(0, steps, steps + 1, device=device, dtype=dtype) / steps
    offset = .008
    values = torch.cos((t + offset) / (1 + offset) * math.pi / 2).square()
    values = values / values[0]
    betas = (1-values[1:]/values[:-1]).clamp(max=.999)
    return (1-betas).cumprod(0)


def masked_noise_loss(model, residual, cond, responsible, timesteps, noise, alpha_bar,
                      stage, previous=None):
    if residual.shape != responsible.shape or noise.shape != residual.shape:
        raise ValueError("Residual, mask and noise shapes must match")
    alpha = alpha_bar[timesteps].view(-1, 1, 1, 1)
    noisy = responsible * (alpha.sqrt()*residual + (1-alpha).sqrt()*noise)
    predicted = model(make_network_input(noisy, cond, responsible, previous), timesteps, stage)
    squared = ((predicted-noise)*responsible).square().flatten(1)
    denominator = responsible.expand_as(residual).flatten(1).sum(1)
    per_image = squared.sum(1) / denominator.clamp_min(1)
    valid = denominator > 0
    return per_image[valid], predicted


def make_network_input(noisy, cond, responsible, previous=None):
    b, _, h, w = noisy.shape
    previous = torch.zeros_like(noisy) if previous is None else previous
    if previous.shape != noisy.shape:
        raise ValueError("Previous-stage result shape differs")
    expanded = [cond["mean"].expand(-1, 1, h, w), cond["mean_correction"].expand(-1, 1, h, w),
                cond["lower"], cond["upper"], cond["known"], responsible, previous]
    result = torch.cat([noisy, cond["details"], *expanded], dim=1)
    if result.shape[1] != 23:
        raise AssertionError(f"Condition network expects 23 channels, got {result.shape[1]}")
    return result


class MeanCorrectionHead(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, 1, 3, padding=1))

    def forward(self, mean, details, epsilon):
        inputs = torch.cat((mean, details), dim=1)
        return self.net(inputs) * epsilon


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, embedding, groups=8):
        super().__init__()
        g1 = min(groups, in_channels)
        while in_channels % g1: g1 -= 1
        g2 = min(groups, out_channels)
        while out_channels % g2: g2 -= 1
        self.norm1 = nn.GroupNorm(g1, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.emb = nn.Linear(embedding, out_channels*2)
        self.norm2 = nn.GroupNorm(g2, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb)).chunk(2, 1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(h))


def timestep_embedding(timesteps, dim):
    half = dim // 2
    scale = math.log(10000) / max(half - 1, 1)
    freq = torch.exp(torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale)
    phase = timesteps.float()[:, None] * freq[None]
    result = torch.cat((phase.sin(), phase.cos()), dim=1)
    return F.pad(result, (0, dim-result.shape[1]))


class ConditionalUNet(nn.Module):
    """Three-scale shared 23-channel conditional U-Net with timestep and stage embedding."""
    def __init__(self, channels=(64, 128, 192), blocks=2):
        super().__init__()
        if len(channels) != 3 or min(channels) < 8 or blocks < 1:
            raise ValueError("Expected three positive U-Net widths and at least one residual block")
        emb = channels[0] * 4
        self.emb_dim = emb
        self.time_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.stage_emb = nn.Embedding(2, emb)
        self.input = nn.Conv2d(23, channels[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = channels[0]
        for level, width in enumerate(channels):
            stack = nn.ModuleList()
            for _ in range(blocks):
                stack.append(ResBlock(current, width, emb)); current = width
            self.down_blocks.append(stack)
            if level < len(channels)-1:
                self.downsamples.append(nn.Conv2d(width, channels[level+1], 3, stride=2, padding=1))
                current = channels[level+1]
        self.middle1 = ResBlock(channels[-1], channels[-1], emb)
        self.middle2 = ResBlock(channels[-1], channels[-1], emb)
        self.upsamples = nn.ModuleList(); self.up_blocks = nn.ModuleList()
        current = channels[-1]
        for level in reversed(range(len(channels))):
            stack = nn.ModuleList()
            for _ in range(blocks):
                skip_width = channels[level]
                stack.append(ResBlock(current + skip_width, channels[level], emb)); current = channels[level]
            self.up_blocks.append(stack)
            if level:
                self.upsamples.append(nn.Conv2d(current, channels[level-1], 3, padding=1))
                current = channels[level-1]
        groups = min(8, current)
        while current % groups: groups -= 1
        self.output_norm = nn.GroupNorm(groups, current)
        self.output = nn.Conv2d(current, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, x, timesteps, stage):
        if x.shape[1] != 23:
            raise ValueError("Conditional U-Net expects 23 input channels")
        emb = self.time_mlp(timestep_embedding(timesteps, self.emb_dim)) + self.stage_emb(stage.long())
        h = self.input(x); saved = []
        for level, stack in enumerate(self.down_blocks):
            for block in stack:
                h = block(h, emb); saved.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
        h = self.middle2(self.middle1(h, emb), emb)
        upsample_index = 0
        for level, stack in zip(reversed(range(len(self.up_blocks))), self.up_blocks):
            for block in stack:
                skip = saved.pop()
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest") if h.shape[-2:] != skip.shape[-2:] else h
                h = block(torch.cat((h, skip), dim=1), emb)
            if level:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = self.upsamples[upsample_index](h); upsample_index += 1
        return self.output(F.silu(self.output_norm(h)))


def sample_stage(model, cond, responsible, previous, alpha_bar, steps=15, eta=0., generator=None,
                 stage=0, initial_noise=None, clip_residual=True):
    if not 1 <= steps <= len(alpha_bar) or not 0 <= eta <= 1:
        raise ValueError("Invalid DDIM sampling steps or eta")
    b, c, h, w = responsible.shape
    state = torch.randn(b, c, h, w, device=responsible.device, dtype=responsible.dtype,
                        generator=generator) if initial_noise is None else initial_noise
    if state.shape != responsible.shape:
        raise ValueError("Initial noise shape differs from stage mask")
    state = state * responsible
    grid = (torch.tensor([len(alpha_bar)-1], device=state.device) if steps == 1 else
            torch.linspace(0, len(alpha_bar)-1, steps, device=state.device).round().long().unique())
    for pos in reversed(range(len(grid))):
        t_value = grid[pos]
        t = torch.full((b,), int(t_value), device=state.device, dtype=torch.long)
        eps = model(make_network_input(state, cond, responsible, previous), t,
                    torch.full_like(t, stage)) * responsible
        abar = alpha_bar[t_value]
        x0 = (state - (1-abar).sqrt()*eps) / abar.sqrt()
        if clip_residual:
            x0 = x0.clamp(-1, 1)
        if pos == 0:
            state = x0 * responsible
        else:
            prior_t = grid[pos-1]
            alpha_prev = alpha_bar[prior_t]
            sigma = eta * torch.sqrt(((1-alpha_prev)/(1-abar) * (1-abar/alpha_prev)).clamp_min(0))
            direction = (1-alpha_prev-sigma.square()).clamp_min(0).sqrt()*eps
            fresh = torch.randn(state.shape, device=state.device, dtype=state.dtype,
                                generator=generator) if eta else 0.
            state = (alpha_prev.sqrt()*x0 + direction + sigma*fresh) * responsible
    return state


class StagedRestorer(nn.Module):
    def __init__(self, mean_head, denoiser, epsilon=8/255, steps=15, schedule_steps=1000,
                 assignment="uncertain_then_certain", disconnected=False, eta=0., clip_residual=True,
                 regression=False):
        super().__init__()
        self.mean_head, self.denoiser = mean_head, denoiser
        self.epsilon, self.steps, self.schedule_steps = epsilon, steps, schedule_steps
        self.assignment, self.disconnected, self.eta = assignment, disconnected, eta
        self.clip_residual, self.regression = clip_residual, regression

    def forward(self, observed, noises=None, *, return_states=False):
        if observed.ndim != 4 or observed.shape[1] != 1:
            raise ValueError("Expected BCHW grayscale input")
        mean, details = decompose(observed)
        mean_delta = self.mean_head(mean, details, self.epsilon)
        mu_hat = mean + mean_delta
        cond = conditions(observed, self.epsilon, mu_hat)
        first_mask, second_mask = masks(cond, self.assignment)
        alpha = cosine_alpha_bar(self.schedule_steps, observed.device, observed.dtype)
        noises = noises or {}
        def generate(mask, previous, stage, noise):
            if self.regression:
                times = torch.zeros(len(observed), device=observed.device, dtype=torch.long)
                prediction = self.denoiser(make_network_input(torch.zeros_like(mask), cond, mask, previous),
                                           times, torch.full_like(times, stage)) * mask
                return prediction.clamp(-1, 1) if self.clip_residual else prediction
            return sample_stage(self.denoiser, cond, mask, previous, alpha,
                2*self.steps if self.assignment == "single" else self.steps, self.eta,
                stage=stage, initial_noise=noise, clip_residual=self.clip_residual)
        r1 = generate(first_mask, None, 0, noises.get("first"))
        previous = None if self.disconnected or self.assignment == "disconnected" else r1
        if self.assignment == "single":
            residual = r1
        else:
            r2 = generate(second_mask, previous, 1, noises.get("second"))
            residual = r1 + r2
        estimate = details + 2*self.epsilon*residual
        raw = reconstruct(mu_hat, estimate)
        if return_states:
            return {"output": raw.clamp(0, 1), "raw": raw, "mean": mu_hat,
                    "first": reconstruct(mu_hat, details + 2*self.epsilon*r1).clamp(0, 1),
                    "residual_first": r1, "residual": residual, "conditions": cond}
        return raw.clamp(0, 1)


def mixed_pairs(clean, adversarial, fraction=.25):
    """Exactly round(batch*fraction) zero pairs; fixed quota with randomized membership."""
    if not 0 <= fraction <= 1 or clean.shape != adversarial.shape:
        raise ValueError("Invalid zero-pair mixture")
    zero = torch.zeros(len(clean), dtype=torch.bool, device=clean.device)
    zero[torch.randperm(len(clean), device=clean.device)[:round(len(clean)*fraction)]] = True
    return torch.where(zero[:, None, None, None], clean, adversarial), zero


def masked_regression_loss(model, target, cond, responsible, stage, previous=None):
    times = torch.zeros(len(target), device=target.device, dtype=torch.long)
    prediction = model(make_network_input(torch.zeros_like(target), cond, responsible, previous),
                       times, torch.full_like(times, stage))
    count = responsible.flatten(1).sum(1)
    per_image = ((prediction-target)*responsible).square().flatten(1).sum(1)/count.clamp_min(1)
    return per_image[count > 0], prediction*responsible


def generate_context(ema_model, cond, responsible, alpha_bar, steps, *, regression=False,
                     clip_residual=True):
    """Only generated predictions; no clean target enters this inference function."""
    with torch.no_grad():
        if regression:
            t = torch.zeros(len(responsible), device=responsible.device, dtype=torch.long)
            prediction = ema_model(make_network_input(torch.zeros_like(responsible), cond, responsible),
                                   t, torch.zeros_like(t))*responsible
            return (prediction.clamp(-1, 1) if clip_residual else prediction).detach()
        return sample_stage(ema_model, cond, responsible, None, alpha_bar, steps,
                            clip_residual=clip_residual).detach()

