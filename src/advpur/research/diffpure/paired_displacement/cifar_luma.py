"""Colour-neutral detail from the paired trajectories, with a matched reference midpoint."""

import torch

from . import cifar_channels as ch
from . import cifar_refine as f, cifar_align as local, mechanism as m


def combine(y_bare, anchor, detail):
    """The added detail has minimum squared norm at fixed per-pixel RGB average."""
    return (0.5 * (y_bare + anchor) + ch.intensity(detail)).clamp(0, 1)


def matched_edge(anchor, light):
    """Match global RMS per image. Do not copy the signal of the classifier or paired original."""
    return m.match(ch.intensity(ch.high(anchor)), light)


def blend(y_bare, anchor, detail):
    light = ch.intensity(detail)
    edge = matched_edge(anchor, light)
    return (0.5 * (y_bare + anchor) + 0.5 * (light + edge)).clamp(0, 1)


def purify(pur, a, method, z=None, guided=True, *, with_edge=False):
    """One image, a fixed VP network, no classifier and no paired original."""
    u, d, b = f.decompose(pur, a, method, z, guided)
    bare = u.clamp(0, 1)
    w = local.align(bare, b, f.observe(pur, bare))
    return (blend if with_edge else combine)(w, b, d)


def sharpened_average(pur, a, method, z=None, guided=True):
    """Reference baseline. Sharpen the midpoint by one 8-bit intensity unit RMS."""
    q, b = f.reconstruct(pur, a, method, z, guided)
    y = local.align(q, b, f.observe(pur, q))
    return (y + 0.5 * (b - y) + matched_edge(b, torch.full_like(b, 1 / 255))).clamp(0, 1)
