"""Separate changes in the equal-channel and zero-sum subspaces of CIFAR-10."""

import torch.nn.functional as F

from . import cifar_refine as f, cifar_align as local


def intensity(x):
    """Orthogonal projection onto span{(1,1,1)} at each pixel."""
    return x.mean(dim=1, keepdim=True).expand_as(x)


def colour(x):
    return x - intensity(x)


def high(x):
    """Subtract a centred separable binomial smoother with mirror boundaries."""
    r = F.pad(x, (1, 1, 1, 1), mode="reflect")
    t = 0.25 * (r[..., 2:] + 2 * r[..., 1:-1] + r[..., :-2])
    return x - 0.25 * (t[:, :, 2:] + 2 * t[:, :, 1:-1] + t[:, :, :-2])


def changes(y, anchor, prediction, reference_mix, input_mix):
    """Return reference, response and fine chromatic changes before clipping."""
    ref = intensity(reference_mix - prediction)
    response = 0.5 * intensity(high(input_mix - reference_mix))
    fine = colour(high(high(anchor - y)))
    return ref, response, fine


def update(y, reference, response, fine):
    return (y + (reference - response) + fine).clamp(0, 1)


def purify(pur, a, method, z=None, guided=True):
    q, b = f.reconstruct(pur, a, method, z, guided)
    y = local.align(q, b, f.observe(pur, q))
    p = f.observe(pur, y)
    t = f.observe(pur, 0.5 * (y + b))
    u = f.observe(pur, 0.5 * (y + a))
    return update(y, *changes(y, b, p, t, u))
