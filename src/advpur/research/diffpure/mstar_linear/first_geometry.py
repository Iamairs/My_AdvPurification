"""Small offline contrasts on the linear MSTAR release. No attack or network training."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .. import trajectory_reference as tr
from ..reference_mechanism.ablation import estimate

SAMPLE_SEED = 28131
TRAIN_SEED = 28132
PER_CLASS = 50
PENALTY = .1
EARLY = ("raw", "noise100", "weak", "first")
TRAJECTORY = ("ddim01", "ddim10", "ddim20")


def subset(labels):
    generator = torch.Generator().manual_seed(SAMPLE_SEED)
    parts = []
    for c in range(10):
        ids = torch.where(labels == c)[0]
        if len(ids) < PER_CLASS:
            raise ValueError("Too few training chips")
        parts.append(ids[torch.randperm(len(ids), generator=generator)[:PER_CLASS]])
    return torch.cat(parts).sort().values


def sigma(process, level):
    a = float(process.alphas_cumprod[level-1])
    return .5*math.sqrt((1-a)/a)


def observe(pur, x, z, *, trajectory=True):
    """One prediction at q=100, e=180, with two different subtraction coefficients."""
    proc = pur.process
    low, high = (sigma(proc, t) for t in (100, 180))
    y = x+low*z
    captured = []

    def record(state, t, **kwargs):
        out = pur.noise_model(state, t, **kwargs)
        captured.append(out[:, :1])
        return out

    first = estimate(proc, record, x, z, 100, 180)
    eps, = captured
    torch.testing.assert_close((y-high*eps).clamp(0, 1), first, atol=1e-6, rtol=0)
    result = dict(raw=x, noise100=y.clamp(0, 1), weak=(y-low*eps).clamp(0, 1), first=first)
    if trajectory:
        # These are x0 estimates along a separate, correctly matched 180/180 DDIM chain.
        result.update(zip(TRAJECTORY, tr.trajectory(pur, x, z), strict=True))
    return result


def features(classifier, x):
    """Unmodified spatial channel means. The last vector goes straight into the frozen fc."""
    stats, last = tr.responses(classifier, x)
    means = [s.chunk(2, 1)[0] for s in tr.blocks(stats)]
    torch.testing.assert_close(means[-1], last)
    return [*means[:3], last]


def fit(train, labels):
    """One affine ridge probe, standardized using its own training observations only."""
    if train.ndim != 2 or len(train) != len(labels) or not train.isfinite().all():
        raise ValueError("Bad probe training features")
    train = train.double()
    mu = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-5)*math.sqrt(train.shape[1])
    z = (train-mu)/scale
    y = F.one_hot(labels, 10).double()
    gram = z.T @ z
    gram.diagonal().add_(PENALTY)
    weights = torch.linalg.solve(gram, z.T @ (y-y.mean(0)))/scale[:, None]
    return weights, y.mean(0)-mu @ weights


def scores(probe, x):
    w, b = probe
    return x.double() @ w+b


def count(logits, labels):
    if logits.shape != (len(labels), 10) or not logits.isfinite().all():
        raise ValueError("Incomplete or invalid predictions")
    return int((logits.argmax(1) == labels).sum())


def pressure(clean, attacked, labels):
    """Fraction of the pairwise clean margin consumed by the most dangerous change."""
    if clean.shape != attacked.shape or len(labels) != len(clean):
        raise ValueError("Mismatched examples")
    def gaps(logits):
        return logits.gather(1, labels[:, None])-logits

    other = ~F.one_hot(labels, clean.shape[1]).bool()
    before, after = [gaps(logits)[other].view(len(labels), -1) for logits in (clean, attacked)]
    ok = before.min(1).values > 0
    ratio = (1-after[ok]/before[ok]).max(1).values
    # A positive remaining gap to every rival is equivalent to a ratio below one.
    if not torch.equal(ratio < 1, after[ok].min(1).values > 0):
        raise ValueError("Inconsistent boundary crossing")
    return ok, ratio


def equal_length(left, right):
    """Offline intervention. Shorten both displacements to the smaller norm on each chip."""
    if left.shape != right.shape or left.ndim < 2:
        raise ValueError("Unpaired displacements")
    a, b = (v.flatten(1).norm(dim=1) for v in (left, right))
    common = torch.minimum(a, b)
    def shrink(x, norm):
        return x*(common/norm.clamp_min(1e-15)).view(-1, *([1]*(x.ndim-1)))
    return shrink(left, a), shrink(right, b)
