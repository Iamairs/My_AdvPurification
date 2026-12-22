"""Spatial release based on independent classifier, scatter and contamination maps."""

import torch
from torch import nn

from .adaptive import innovations, sample
from .policies import times
from .protection import expand_support
from .routing import allocate, attention, resize


def center(v):
    u = v - v.mean((-2, -1), keepdim=True)
    # Do not amplify weak or almost constant score fields.
    return u / u.abs().amax((-2, -1), keepdim=True).clamp_min(1)


def allocations(att, maps, safety=0.65):
    """Return bounded fields. H is classifier saliency, s is a preservation score."""
    if not 0 <= safety <= 1:
        raise ValueError("Invalid protection strength")
    s = expand_support(maps["scatter"], 4)
    height, width = s.shape[-2:]
    offset = (height // 2, width // 2)
    h = allocate(att, (height, width))
    a = resize(((maps["support"] - 0.55) * 10).sigmoid(), (height, width))
    danger = a.mean((-2, -1), keepdim=True)
    mixed = 4 * danger * (1 - danger)
    protected = a * (1 - safety * s)
    joint = center(protected)
    # Prefer classifier attention for spatially extensive contamination.
    # Restrict it near protected points and defer to A on mixed-support inputs.
    raw = (1 - mixed) * h + mixed * center(a)
    conditioned = center((1 + raw) * (1 - safety * s))
    fields = {
        "even": torch.zeros_like(s),
        "attn": h,
        "local": center(a),
        "scatter": center(-safety * s),
        "combined": joint,
        "shifted": joint.roll(offset, (-2, -1)),
        "shifted_scatter": center(a * (1 - safety * s.roll(offset, (-2, -1)))),
        "conditioned": conditioned,
    }
    return fields, {
        "importance": h,
        "support_score": a,
        "protection": s,
        "mixed": mixed,
    }


class SpatialSchedule(nn.Module):
    """A differentiable, single-observation spatial release schedule."""

    def __init__(self, base, evidence, layout="conditioned", safety=0.65):
        super().__init__()
        self.base = base
        self.evidence = evidence
        self.layout = layout
        self.safety = safety

    def forward(self, x, draws=None, return_maps=False):
        if draws is None:
            draws = innovations(x, self.base.grid)
        g = self.base.evidence(x)[0][self.base.gate]
        att = attention(self.base.classifier, x)
        maps = self.evidence(x)
        fields, extra = allocations(att, maps, self.safety)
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
            return z, {**maps, **extra, "T": t, "gate": g}
        return z
