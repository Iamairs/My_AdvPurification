"""Classifier-free proposal from predicted scattering neighborhoods and dark returns."""

import torch
import torch.nn.functional as F
from torch import nn

from .adaptive import innovations, sample
from .policies import times
from .protection import expand_support
from .routing import allocate, resize
from .spatial import average


def circle_sum(x, radius):
    if not 1 <= radius <= x.shape[-1] // 2:
        raise ValueError("Expected a positive local radius")
    axis = torch.arange(-radius, radius + 1, device=x.device)
    kernel = (axis[:, None].square() + axis.square() <= radius**2).to(x)
    return F.conv2d(x, kernel[None, None], padding=radius)


def zone_maps(x, maps, radius=16, darkness=0.23, transition=0.025):
    if not 0 < darkness < 1 or transition <= 0 or x.shape != maps["scatter"].shape:
        raise ValueError("Invalid observations or scores")
    s = maps["scatter"]
    a = resize(maps["support"], x.shape[-2:])
    n = -torch.expm1(-circle_sum(s.pow(4), radius) / 3.5)
    d = ((darkness - average(x, 7)) / transition).sigmoid()
    z = n + (1 - n) * d
    peaks = ((x - 0.72) / transition).sigmoid()
    bright = -torch.expm1(-circle_sum(peaks.pow(4), radius) / 3.5)
    scores = {
        "near": n,
        "dark": d,
        "zone": z,
        "zone_local": z * (0.5 + a),
        "zone_guard": z * (1 - 0.65 * expand_support(s, 4)),
        "bright_zone": bright + (1 - bright) * d,
    }
    fields = {key: allocate(value, x.shape[-2:]) for key, value in scores.items()}
    shift = tuple(k // 2 for k in x.shape[-2:])
    fields["zone_shift"] = fields["zone"].roll(shift, (-2, -1))
    return fields, scores


class ZonePurifier(nn.Module):
    """Only the gate, S/A and frozen denoiser are required to produce the image."""

    def __init__(self, base, evidence, layout="zone", **settings):
        super().__init__()
        self.base = base
        self.evidence = evidence
        self.layout = layout
        self.settings = settings

    def forward(self, x, draws=None, return_maps=False):
        if draws is None:
            draws = innovations(x, self.base.grid)
        spatial = self.evidence(x)
        fields, scores = zone_maps(x, spatial, **self.settings)
        g = self.base.evidence(x)[0][self.base.gate]
        t = times(
            g,
            fields[self.layout],
            self.base.high,
            self.base.grid[0],
            self.base.delta,
            self.base.floor,
        )
        with torch.autocast(
            x.device.type, dtype=torch.bfloat16, enabled=self.base.bf16
        ):
            z = sample(
                self.base.prior,
                x,
                t,
                self.base.grid,
                draws,
                self.base.eta,
                variance=self.base.variance,
            )
        if return_maps:
            return z, {**spatial, **scores, "gate": g, "T": t}
        return z
