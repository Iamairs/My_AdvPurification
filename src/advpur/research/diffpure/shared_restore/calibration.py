"""Separate changes in the estimated corruption from a final semantic adjustment."""
import torch
from torch import nn

from .. import layer_guidance
from . import guided, fusion, cues


def components(d):
    fine = fusion.local_mean(d, 3)
    low = fusion.local_mean(d, 9)
    return low, fine-low, d-fine


def structure_weight(x, threshold=.1):
    """Continuous protection for strong local brightness contrasts anywhere in the image."""
    if threshold <= 0:
        raise ValueError("Nonpositive contrast scale")
    contrast = fusion.local_mean(x, 3)-fusion.local_mean(x, 17)
    return 1/(1+(contrast/threshold).square())


def rescale(x, z, bands=(1., 1., 1.), *, protect=False, bound=False):
    if len(bands) != 3 or min(bands) < 0:
        raise ValueError("Three nonnegative gains required")
    if bands == (1., 1., 1.):
        return z
    diff = z-x
    if len(set(bands)) == 1:
        change = (bands[0]-1)*diff
    else:
        change = sum((k-1)*f for k, f in zip(bands, components(diff)))
    if protect:
        change = change*structure_weight(z)
    output = z+change
    return guided.box(x, output) if bound else output.clamp(0, 1)


def sharpen(x, z, power, radius=8.):
    """Temper the estimated signed correction within a fixed symmetric displacement bound."""
    if power < 1 or radius <= 0:
        raise ValueError("Expected sharpening power >= 1 and positive radius")
    size = radius/255
    v = ((z-x)/size).clamp(-1+1e-6, 1-1e-6)
    return (x+size*torch.tanh(power*torch.atanh(v))).clamp(0, 1)


def iterate(net, x, start, v, steps=6, strength=1.5, rule="agreement", bound=True):
    """Shrink the update once the image already supports the proposed decision."""
    if steps < 1 or strength <= 0 or rule not in ("agreement", "constant", "confidence"):
        raise ValueError("Invalid correction rule")
    z = start
    for _ in range(steps):
        if rule == "agreement":
            gain = (2*(1-guided.agreement(net, z, v))).clamp(0, 1).flatten()
        elif rule == "confidence":
            gain = fusion.certainty(net.backbone.fc(v)).flatten()
        else:
            gain = x.new_ones(len(x))
        z = layer_guidance.steer(net, z.clone(), v, gain, strength)
        if bound:
            z = guided.box(x, z)
    return z


class CalibratedRestore(nn.Module):
    """One shared network, an optional trained spatial head, and the same frozen reference throughout."""

    def __init__(self, shared, head=None, *, bands=(1., 1., 1.), protect=False, bound=True,
                 steps=6, strength=1.5, rule="agreement"):
        super().__init__()
        self.shared, self.head = shared, head
        self.bands, self.protect, self.bound = bands, protect, bound
        self.steps, self.strength, self.rule = steps, strength, rule

    def forward(self, x, noise=None):
        observation = cues.early(self.shared, x, noise)
        if self.head is None:
            base = cues.neutral(self.shared, x, 8)
        else:
            f = cues.fields(self.shared, x, mode=self.head.mode, observed=observation)
            base = self.head(x, f)
        start = rescale(x, base, self.bands, protect=self.protect, bound=self.bound)
        return iterate(self.shared.classifier, x, start, observation[1], self.steps, self.strength,
                       self.rule, self.bound)
