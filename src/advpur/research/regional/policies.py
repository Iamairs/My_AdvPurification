"""Single-observation policies for global time and equal-mean spatial reallocation."""

import torch
from torch import nn

from .adaptive import innovations, sample
from .gates import calibrated
from .routing import allocate, attention, relative, structure


class Evidence(nn.Module):
    """Map one chip to scalar gates and spatial features. No paired input or true label."""

    def __init__(self, restorer, bounds, local, calibration, texture):
        super().__init__()
        self.restorer = restorer
        self.local = local
        self.texture = texture
        self.register_buffer("bounds", bounds)
        self.register_buffer("calibration", calibration)

    def forward(self, x):
        a = self.restorer(x)[1]
        low, high = self.bounds.unbind()
        old_logit = 6 * (a.mean((2, 3), keepdim=True) - (high + low) / 2) / (high - low)
        loc = self.local(x).sigmoid()
        texture, _ = self.texture(x)
        gates = {
            "fixed": torch.ones_like(texture),
            "legacy": old_logit.sigmoid(),
            "local": calibrated(loc.mean((2, 3), keepdim=True), self.calibration),
            "texture": texture.sigmoid(),
            "fusion": (0.5 * old_logit + texture).sigmoid(),
        }
        return gates, loc


def priorities(x, classifier, local=None):
    size = x.shape[-2:]
    att = attention(classifier, x)
    w = allocate(att, size)
    axis = torch.linspace(-1, 1, 16, device=x.device, dtype=x.dtype)
    center = torch.exp(-4 * (axis[:, None].square() + axis.square())).expand_as(att)
    fields = {
        "uniform": torch.zeros_like(w),
        "attention": w,
        "shift": w.roll((size[0] // 2, size[1] // 2), (-2, -1)),
        "center": allocate(center, size),
        "structure": allocate(structure(x), size),
        "reverse": -w,
    }
    if local is not None:
        fields["joint"] = allocate(att * (0.5 + relative(local)), size)
    return fields


def times(gate, allocation, high, limit, delta=60, floor=1):
    """Convex combination of a uniform floor and the high spatial schedule."""
    if not 1 <= floor <= high <= limit or delta < 0:
        raise ValueError("Invalid time budget")
    amplitude = min(delta, high - 1, limit - high)
    return floor + gate * ((high - floor) + amplitude * allocation)


class AdaptivePurifier(nn.Module):
    """Observation-only differentiable DDIM with external noise for exact replay."""

    def __init__(
        self,
        prior,
        classifier,
        evidence,
        grid,
        eta,
        high,
        gate,
        layout,
        delta=60,
        floor=1,
        variance="small",
        bf16=False,
    ):
        super().__init__()
        self.prior = prior
        self.classifier = classifier
        self.evidence = evidence
        self.grid = tuple(grid)
        self.eta = eta
        self.high = high
        self.gate = gate
        self.layout = layout
        self.delta = delta
        self.floor = floor
        self.variance = variance
        self.bf16 = bf16

    def forward(self, x, draws=None, return_maps=False):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected MSTAR chips")
        if draws is None:
            draws = innovations(x, self.grid)
        gates, local = self.evidence(x)
        g = gates[self.gate]
        if self.layout == "uniform":
            w = torch.zeros_like(x)
        else:
            w = priorities(x, self.classifier, local)[self.layout]
        t = times(g, w, self.high, self.grid[0], self.delta, self.floor)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            z = sample(
                self.prior, x, t, self.grid, draws, self.eta, variance=self.variance
            )
        if return_maps:
            return z, {"gate": g, "local": local, "T": t, "allocation": w}
        return z
