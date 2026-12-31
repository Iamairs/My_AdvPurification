"""Vector diagnostics. Targets, clean drift and mismatches are scoring-only."""
from __future__ import annotations

import torch

EPS = 1e-8
SHORT = ("blur", "noise", "zero10", "zero30", "zero80", "pair30", "pair100",
         "ddim01", "ddim20", "strong", "q140")


def step(a, y, rms=1.):
    """Take a fixed RMS step in gray units before clipping, no target access."""
    delta = y-a
    length = delta.square().flatten(1).mean(1).sqrt()
    return (a+delta*(rms/255/length.clamp_min(EPS))[:, None, None, None]).clamp(0, 1)


def unit(x):
    length = x.norm(dim=1)
    return x/length.clamp_min(EPS)[:, None], length


def dot(a, b):
    return (a*b).sum(1)


def paired(x, a, y, clean_y, *, stride=10):
    """Rows interleave balanced classes. Controls use a different ID of the same class."""
    if len(x) <= stride or len(x) % stride or any(t.shape != x.shape for t in (a, y, clean_y)):
        raise ValueError("Need aligned class rounds")
    u, d = (x-a).flatten(1), (y-a).flatten(1)
    ux, length = unit(u)
    dy, size = unit(d)
    cos = dot(ux, dy)
    bias = (clean_y-x).flatten(1)
    oracle, _ = unit(d-bias)
    other, _ = unit((x.roll(stride, 0)-a).flatten(1))
    # Shared starting point can align both directions even with an unrelated endpoint.
    # Remove the radial direction toward this batch's unlabeled input centroid.
    radial, _ = unit((a.mean(0, keepdim=True)-a).flatten(1))
    def tangent(v):
        return unit(v-radial*dot(radial, v)[:, None])[0]
    end = (y-x).flatten(1).norm(dim=1)
    return dict(valid=(length>EPS)&(size>EPS), length=length, move=size,
                cos=cos, closer=end<length, end=end, oracle=dot(oracle, ux),
                donor=dot(dy, other), swap=dot(dy.roll(stride, 0), ux),
                radial=dot(radial, ux), partial=dot(tangent(ux), tangent(dy)),
                drift=bias.norm(dim=1), best=cos.clamp_min(0).square())


def local(x, previous, y):
    """A different origin from paired(): previous estimate rather than received image."""
    u, before = unit((x-previous).flatten(1))
    d, size = unit((y-previous).flatten(1))
    return dict(valid=(before>EPS)&(size>EPS), cos=dot(u, d),
                closer=(y-x).flatten(1).norm(dim=1)<before)


def agreement(a, y, repeat):
    first, _ = unit((y-a).flatten(1))
    second, _ = unit((repeat-a).flatten(1))
    return dot(first, second)
