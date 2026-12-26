"""Bounded bias removal from a conditional-mean estimate, keeping bright and dark contrasts."""
import torch
from torch import nn

from . import calibration, cues, fusion, guided


def mean(d, size):
    if size == 0:
        return d.mean((2, 3), keepdim=True)
    return fusion.local_mean(d, size)


def expand(x, z, *, gain=2., size=9, detail=1., protect=0., limit=8., dc=1., mode="linear"):
    """Gain=detail=dc=1 recovers the prediction (within the specified display bounds)."""
    if (limit <= 0 or not 0 <= protect <= 1 or min(detail, gain, dc) < 0
            or size < 0 or (size and size % 2 == 0)):
        raise ValueError("Invalid scale or gain")
    residual = z-x
    offset = mean(residual, 0)
    slow = mean(residual, size)
    correction = (gain-1)*(slow-offset)+(detail-1)*(residual-slow)+(dc-1)*offset
    if mode == "temperature":
        desired = calibration.sharpen(x, z, detail, radius=limit)
        addition = desired-z
        correction = correction-(detail-1)*(residual-slow)+(addition-mean(addition, size))
    elif mode != "linear":
        raise ValueError("Unknown gain law")
    if protect:
        correction = correction*(1-protect*(1-calibration.structure_weight(z)))
    return guided.box(x, z+correction, radius=limit)


def resolve(net, x, start, target, strength, steps, fraction=1.):
    if steps == 0:
        return start
    z = calibration.iterate(net, x, start, target, strength=strength, steps=steps)
    return start+(z-start)*fraction


class BoundedBias(nn.Module):
    """The same high-noise observation can be used both to predict and to check the correction."""

    def __init__(self, shared, head, *, params, strength=1.5, steps=6):
        super().__init__()
        self.shared, self.head = shared, head
        self.params = dict(params)
        self.strength, self.steps = strength, steps

    def forward(self, x, noise=None):
        observations = cues.early(self.shared, x, noise)
        features = cues.fields(self.shared, x, mode=self.head.mode, observed=observations)
        start = expand(x, self.head(x, features), **self.params)
        return resolve(self.shared.classifier, x, start, observations[1], self.strength, self.steps)
