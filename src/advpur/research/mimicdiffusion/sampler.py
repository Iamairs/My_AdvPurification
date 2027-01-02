"""Reverse DDPM, parameterized by the current clean estimate. No classifier or label here."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Guidance:
    # i is the zero-based number of already completed reverse steps.
    first: int = 21
    last: int = 89
    rho: float = 3000.
    reference_batch: int = 16
    interpolation: str = "nearest"
    rule: str = "public"
    long: bool = True
    short: bool = True

    def __post_init__(self):
        if not (0 <= self.first <= self.last < 100 and self.rho > 0 and self.reference_batch >= 1):
            raise ValueError("Invalid guidance schedule")
        if self.interpolation not in ("nearest", "bicubic") or self.rule not in ("public", "sum", "spatial"):
            raise ValueError("Unexpected protocol")
        if self.rule != "public" and (self.interpolation != "bicubic" or (self.first, self.last) != (50, 80)):
            raise ValueError("Algorithm 1 uses bicubic guidance with 50 through 20 steps remaining")


def schedule(device):
    # Match the caller's original float64 linspace -> float32 -> on-device cumulative product.
    beta = torch.from_numpy(np.linspace(1e-4, .02, 1000)).float().to(device)
    alpha = (1 - torch.cat([beta.new_zeros(1), beta])).cumprod(0)
    ticks = torch.arange(1000, 0, -10, device=device)
    a, b = alpha[ticks], alpha[ticks - 10]
    std = ((1 - a / b) * (1 - b) / (1 - a)).sqrt()
    return (ticks - 1).float(), a.sqrt(), (1 - a).sqrt(), b.sqrt(), std, (1 - b - std**2).sqrt()


def cubic_operator(side, device):
    """Separable 4× bicubic resize and exact transpose without nondeterministic CUDA scatter."""
    basis = torch.eye(side, dtype=torch.float32).reshape(side, 1, 1, side)
    rows = F.interpolate(basis, size=(1, 4 * side), mode="bicubic", align_corners=False)
    return rows[:, 0, 0].T.contiguous().to(device)


def bicubic_pullback(image, target, op):
    # Apply the transform to both operands before subtraction, as in Eq. 12.
    hi = (op @ image @ op.T - op @ target @ op.T).sign()
    return op.T @ hi @ op


def public_grad(estimate, target, root_a, spec, op):
    """Frozen-epsilon derivative of the two mean losses in the released evaluation path."""
    denom = spec.reference_batch * estimate.size(-1) * estimate.size(-2)
    raw = (estimate - target).sign() * (1 / denom) / root_a
    # With nearest-neighbor 4× each of 16 identical terms gets 1/16 of the weight.
    high = raw
    if spec.short and spec.interpolation == "bicubic":
        high = bicubic_pullback(estimate, target, op) * (1 / (16 * denom)) / root_a
    amplitude = spec.rho * root_a
    return (amplitude * raw if spec.long else 0.) + (amplitude * high if spec.short else 0.)


def paper_grad(state, estimate, target, root_a, spec, op, create_graph):
    """The full denoiser Jacobian transpose, evaluated at this state (Eq. 11–14)."""
    pixels = estimate.size(-1) * estimate.size(-2)
    direction = torch.zeros_like(estimate)
    if spec.long:
        direction = (estimate - target).sign()
        if spec.rule == "spatial":
            direction = direction / pixels
    if spec.short:
        short = bicubic_pullback(estimate, target, op)
        direction = direction + (short if spec.rule == "sum" else short / (pixels * 16))
    grad, = torch.autograd.grad(estimate, state, grad_outputs=direction, create_graph=create_graph)
    # The σ in Eqs. 1 and 3 is the cumulative signal coefficient, not EDM's additive noise std.
    return grad / root_a.pow(4)


def generator(x, seed):
    return None if seed is None else torch.Generator(device=x.device).manual_seed(seed)


def draw(x, rng):
    return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng)


def initial(x, rng):
    # The authors' forward() draws a discarded q_sample before calling the pure-noise sampler.
    draw(x, rng)
    return draw(x, rng)


class MimicDiffusion(nn.Module):
    """Fixed 100-step sampler. Inputs in [0,1], one reference, no pixel conditioning at T."""
    def __init__(self, net, side, channels, spec=Guidance(), *, edm=False):
        super().__init__()
        self.net = net.eval().requires_grad_(False)
        self.side, self.channels, self.spec, self.edm = side, channels, spec, edm

    def prediction(self, state, t, ra, rb):
        if self.edm:
            # x_t/sqrt(alpha_bar) = x_0 + sigma_EDM * epsilon.
            clean = self.net(state / ra, (rb / ra).expand(len(state)), force_fp32=True)
            eps = (state - ra * clean) / rb
        else:
            raw = self.net(state, t.expand(len(state)).contiguous())
            if raw.shape[1] not in (self.channels, 2 * self.channels):
                raise ValueError("Unexpected epsilon or learned-variance channels")
            eps = raw[:, :self.channels]
            clean = (state - rb * eps) / ra
        return clean, eps

    def forward(self, image, *, seed=None, callback=None, raw=False):
        if (image.ndim != 4 or image.shape[1:] != (self.channels, self.side, self.side)
                or not len(image) or image.dtype != torch.float32):
            raise ValueError("Expected a native float32 image batch")
        if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Input must be in [0,1]")
        spec = self.spec
        ref = (image - .5) * 2
        rng = generator(image, seed)
        state = initial(image, rng)
        timetable = schedule(image.device)
        op = cubic_operator(self.side, image.device) if spec.interpolation == "bicubic" else None
        graph = torch.is_grad_enabled() and image.requires_grad
        for i, (t, ra, rb, prev, std, residual) in enumerate(zip(*timetable)):
            guided = spec.first <= i <= spec.last and (spec.long or spec.short)
            shift = 0.
            if guided and spec.rule != "public":
                # Reference is held fixed in the inner partial derivative. Optional outer graph
                # preserves the true local derivative of sign (zero almost everywhere).
                with torch.enable_grad():
                    if not state.requires_grad:
                        state = state.detach().requires_grad_()
                    estimate, eps = self.prediction(state, t, ra, rb)
                    shift = paper_grad(state, estimate, ref, ra, spec, op, graph)
                if not graph:
                    estimate, eps = estimate.detach(), eps.detach()
            else:
                estimate, eps = self.prediction(state, t, ra, rb)
                if guided:
                    shift = public_grad(estimate, ref, ra, spec, op)
            state = prev * estimate + std * draw(image, rng) + residual * eps - shift
            if callback is not None:
                callback(i, estimate.detach(), state.detach(), shift.detach() if guided else None)
        pixels = state / 2 + .5
        return pixels if raw else pixels.clamp(0, 1)
