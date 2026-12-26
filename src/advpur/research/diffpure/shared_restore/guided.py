"""Short image corrections with a shared semantic observation and an optional spatial estimate."""
import torch
from torch import nn
from torch.nn import functional as F

from . import cues, fusion


def box(x, proposed, radius=8.):
    if radius <= 0 or x.shape != proposed.shape:
        raise ValueError("Invalid box constraint")
    return (x+(proposed-x).clamp(-radius/255, radius/255)).clamp(0, 1)


def match_size(x, proposed, size_reference):
    """Match the RMS before clipping to the display interval. Report the actual displacement too."""
    if x.shape != proposed.shape or x.shape != size_reference.shape:
        raise ValueError("Misaligned images")
    def rms(v):
        return ((v-x).square().mean((1, 2, 3), keepdim=True)+1e-14).sqrt()
    return (x+(proposed-x)*(rms(size_reference)/rms(proposed))).clamp(0, 1)


def corrected(net, x, start, v, strength=1.5, steps=10, *, fraction=1., bounded=False):
    if strength <= 0 or steps < 1:
        raise ValueError("Expected positive edit parameters")
    update = fusion.fit_target(net, start, v, steps=steps, strength=strength)
    z = start+(update-start)*fraction if fraction != 1. else update
    return box(x, z) if bounded else z.clamp(0, 1)


def low_start(x, low, power):
    if power < 0:
        raise ValueError("Expected nonnegative strength")
    return (x+power*(low-x)).clamp(0, 1)


def agreement(net, x, v):
    # Continuous agreement in the original head, without a true class or hard switching.
    a = F.softmax(net(x), dim=1)
    b = F.softmax(net.backbone.fc(v), dim=1)
    return (a*b).sum(1)[:, None, None, None]


class ShortRestore(nn.Module):
    """Two high-level estimates plus zero or one low-level estimate. No stored templates."""

    def __init__(self, shared, *, level=8, power=1., strength=1.5, steps=10, fraction=1.,
                 bounded=False, protect=0.):
        super().__init__()
        if not 0 <= protect <= 1 or not 0 <= fraction <= 1 or not 0 <= level <= 1000:
            raise ValueError("Bad correction parameters")
        self.shared = shared
        self.level, self.power, self.protect = level, power, protect
        self.strength, self.steps, self.fraction, self.bounded = strength, steps, fraction, bounded

    def forward(self, x, noise=None):
        net = self.shared.classifier
        _, v = cues.early(self.shared, x, noise)
        z = low_start(x, cues.neutral(self.shared, x, self.level), self.power) if self.level else x
        output = corrected(net, x, z, v, self.strength, self.steps, fraction=self.fraction, bounded=self.bounded)
        if self.protect:
            weight = 1-self.protect*agreement(net, x, v)
            output = (x+weight*(output-x)).clamp(0, 1)
        return output
