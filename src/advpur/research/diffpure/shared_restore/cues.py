"""Observations of a single prior, at the same pixel coordinates as the SAR input."""
import torch

from ..reference_mechanism.ablation import estimate
from .fusion import fit_target, local_mean

# Columns 0:3 are conventional full-frame features. No position or class channels.
FIELDS = ("input", "fine", "contrast", "low16", "low48", "early", "guide", "guide16")
MODES = {
    "input": (0, 1, 2),
    "low": (0, 1, 2, 3, 4),
    "maps": (0, 1, 2, 3, 4, 5),
    "semantic": (0, 1, 2, 3, 4, 6, 7),
    "all": tuple(range(len(FIELDS))),
    "early": (0, 1, 2, 5, 6),
}


def neutral(model, x, level):
    """Apply the prior at a chosen scale without injecting new noise into the observation."""
    pur = model.purifier
    return estimate(pur.process, pur.noise_model, x, torch.zeros_like(x), 0, level)


def early(model, x, noise):
    if noise is None:
        noise = torch.randn_like(x)
    a, first = model.observe(x, noise)
    b, second = model.observe(x, -noise)
    return (a+b)*.5, (first+second)*.5


def from_cache(record, device):
    return tuple(.5*(record[a].to(device)+record[b].to(device))
                 for a, b in (("plus", "minus"), ("vplus", "vminus")))


def guide(net, x, reference):
    # A short local move toward the predicted deep vector. The head sees its
    # displacement, never a label, gradient of a known class, or clean target.
    z = fit_target(net, x, reference, steps=4, strength=1.5)
    return (z-x)*(255/3)


def fields(model, x, noise=None, *, mode="all", observed=None, lows=None):
    if x.ndim != 4 or x.size(1) != 1 or min(x.shape[-2:]) < 17:
        raise ValueError("Expected a grayscale full-field image")
    columns = MODES[mode]
    parts = [(x-.375)*8, (x-local_mean(x, 3))*12, (local_mean(x, 5)-local_mean(x, 17))*16]
    parts.extend([torch.zeros_like(x)]*(len(FIELDS)-3))
    if 3 in columns:
        a, b = lows if lows is not None else (neutral(model, x, t) for t in (16, 48))
        parts[3], parts[4] = (a-x)*(255/6), (b-x)*(255/12)
    if 5 in columns or 6 in columns:
        u, v = early(model, x, noise) if observed is None else observed
        if 5 in columns:
            parts[5] = (u-x)*8
        if 6 in columns:
            parts[6] = guide(model.classifier, x, v)
        if 7 in columns:
            parts[7] = guide(model.classifier, a, v)
    return torch.cat(parts, dim=1)


def masked(batch, mode):
    if batch.size(1) != len(FIELDS):
        raise ValueError("Wrong number of observations")
    use = MODES[mode]
    if len(use) == len(FIELDS):
        return batch
    active = batch.new_tensor([i in use for i in range(len(FIELDS))])
    return batch*active[None, :, None, None]
