"""Divide and Conquer, following GaozhengPei/Purification fbb99ce (MIT).

See docs/research/divide_conquer/sources for provenance. The input and returned
images are in [0,1]. The special RGB attention probe is separate from readout.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Plan:
    high: int = 200
    low: int = 100
    grid: int = 500
    jumps: int = 3
    mode: str = "attention"
    threshold: float = .9
    fraction: float | None = None

    def __post_init__(self):
        if self.mode not in {"attention", "uniform", "shift", "empty", "full"}:
            raise ValueError("Unknown mask mode")
        if not 0 < self.grid <= 1000 or 1000 % self.grid:
            raise ValueError("Grid must divide the 1000-step horizon")
        stride = 1000 // self.grid
        if not 0 <= self.jumps or not 0 < self.high < 999 or self.high+self.jumps >= 1000 or self.high % stride:
            raise ValueError("Invalid upper timestep or jump length")
        if self.mode != "uniform" and not (0 < self.low < self.high and self.low % stride == 0):
            raise ValueError("The two noise levels must be on the same grid")
        if not 0 <= self.threshold <= 1 or self.fraction is not None and not 0 < self.fraction <= 1:
            raise ValueError("Invalid attention threshold or area")

    @property
    def steps(self):
        return range(self.high, 0, -(1000 // self.grid))

    @property
    def pairs(self):
        stride = 1000 // self.grid
        return tuple((t, t-stride, self.mode != "uniform" and t-stride >= self.low) for t in self.steps)


def taps(reader):
    """Feature maps used by the official WRN or by the ResNet transfer."""
    net = getattr(reader, "backbone", reader)
    if hasattr(net, "block1"):
        return [block.layer[-1].relu2 for block in (net.block1, net.block2, net.block3)] + [net.relu]
    return [block[-1] for block in (net.layer1, net.layer2, net.layer3, net.layer4)]


def spatial_energy(activation, size, *, cpu_interpolation=False):
    energy = activation.abs().square().sum(1, keepdim=True)
    if cpu_interpolation:  # Author implementation resizes on CPU.
        energy = energy.cpu()
    heat = F.interpolate(energy, size=size, mode="bilinear", align_corners=False)
    delta = heat - heat.amin((-2, -1), keepdim=True)
    span = delta.amax((-2, -1), keepdim=True)
    # The author's comparison with NaN on a flat layer never sets a pixel.
    return delta / torch.where(span > 0, span, torch.ones_like(span))


@torch.no_grad()
def attention(reader, x, *, author_rgb=False):
    """A hard mask has zero derivative off the threshold, as in the release.

    Recompute on the current input, including when it changes in an EOT run.
    Only this discrete selector is outside autograd. Neither diffusion nor
    the repeatedly re-noised exterior is detached from the input.
    """
    if reader.training:
        raise ValueError("Use a frozen evaluation reader")
    probe = x
    if author_rgb:
        if x.shape[1] != 3 or hasattr(reader, "normalize"):
            raise ValueError("The official feature-only normalization requires the raw RGB WRN")
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        probe = (((x-.5)*2).clamp(-1, 1)-mean)/std
    values = []
    handles = []
    try:
        for layer in taps(reader):
            handles.append(layer.register_forward_hook(lambda m, a, out: values.append(out.detach())))
        reader(probe)
    finally:
        for handle in handles:
            handle.remove()
    if len(values) != 4:
        raise RuntimeError("Expected exactly four feature maps")
    layers = [spatial_energy(v, x.shape[-2:], cpu_interpolation=author_rgb) for v in values]
    return torch.stack(layers).amax(0).to(x.device)


def select(heat, plan):
    if plan.mode == "uniform":
        raise ValueError("Uniform DDIM has no mask")
    if plan.mode == "empty":
        return torch.zeros_like(heat)
    if plan.mode == "full":
        return torch.ones_like(heat)
    if plan.fraction is None:
        mask = (heat >= plan.threshold).to(heat)
    else:
        flat = heat.flatten(1)
        k = int(flat.shape[1]*plan.fraction)
        mask = torch.zeros_like(flat).scatter_(1, flat.topk(k, 1).indices, 1.).view_as(heat)
    if plan.mode == "shift":
        return mask.roll((heat.shape[-2]//2, heat.shape[-1]//2), dims=(-2, -1))
    return mask


@lru_cache(maxsize=4)
def coefficients(device):
    alpha = 1. - np.linspace(1.e-4, .02, 1000, dtype=np.float64)
    ab = alpha.cumprod()
    # q() and single forward jumps use FP64 roots cast to FP32. The DDIM
    # expressions take roots *after* casting the cumulative alphas to FP32.
    def cast(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    cum = cast(ab)
    return (cast(np.sqrt(ab)), cast(np.sqrt(1-ab)), cast(np.sqrt(alpha)),
            cast(np.sqrt(1-alpha)), cum.sqrt(), (1.-cum).sqrt())


def sample(model, x, plan, mask=None, *, use_checkpoint=True):
    """One stochastic path, including the last t=2 -> 0 pair at grid=500.

    Seed torch's generator outside to couple fields between controls. Keep
    the otherwise unused eta=0 draws so replay matches the released sampler.
    """
    if x.ndim != 4 or x.dtype != torch.float32:
        raise ValueError("Expected a BCHW FP32 image")
    if plan.mode == "uniform":
        if mask is not None:
            raise ValueError("Uniform DDIM must not replace the exterior")
    elif mask is None or mask.shape != x[:, :1].shape or mask.device != x.device:
        raise ValueError("Expected a Bx1xHxW mask")
    a, b, step_a, step_b, signal, noise = coefficients(x.device)
    clean = ((x-.5)*2).clamp(-1, 1)
    state = a[plan.high]*clean + b[plan.high]*torch.randn_like(clean)
    for t, tau, local in plan.pairs:
        if local:
            exterior = a[t]*clean + b[t]*torch.randn_like(clean)
            state = state*mask + exterior*(1.-mask)
            for _ in range(plan.jumps):
                t += 1
                state = step_a[t]*state + step_b[t]*torch.randn_like(state)
        clock = torch.full((len(x),), t, device=x.device, dtype=torch.float32)
        if use_checkpoint and torch.is_grad_enabled() and state.requires_grad:
            pred = checkpoint(model, state, clock, use_reentrant=False)
        else:
            pred = model(state, clock)
        if pred.shape[1] not in (x.shape[1], 2*x.shape[1]):
            raise ValueError("Expected epsilon, optionally followed by variance channels")
        epsilon = pred[:, :x.shape[1]]
        state = signal[tau]*(state-noise[t]*epsilon)/signal[t] + noise[tau]*epsilon
        torch.randn_like(state)
    return (state/2+.5).clamp(0, 1)


class Defense(nn.Module):
    def __init__(self, reader, model, plan=Plan(), *, author_rgb=False):
        super().__init__()
        self.reader, self.model = reader, model
        self.author_rgb, self.plan = author_rgb, plan

    def mask(self, x):
        if self.plan.mode == "uniform":
            return None
        return select(attention(self.reader, x, author_rgb=self.author_rgb), self.plan)

    def purify(self, x):
        return sample(self.model, x, self.plan, self.mask(x))

    def forward(self, x):
        return self.reader(self.purify(x))
