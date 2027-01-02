"""Paired decisions on the same 200 original images. Uses only NumPy."""
from __future__ import annotations

import numpy as np


def bootstrap(labels, seed, draws):
    """Return counts for paired, stratified resampling. One column per original, not per view."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or draws < 1:
        raise ValueError("Expected a nonempty vector of original labels")
    counts = np.zeros((draws, len(labels)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for y in np.unique(labels):
        loc = np.flatnonzero(labels == y)
        n = len(loc)
        counts[:, loc] = rng.multinomial(n, np.full(n, 1/n), size=draws)
    return counts


def interval(counts, values):
    """Average repeated conditions before resampling matched originals."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or len(v) == 0 or not np.isfinite(v).all() or v.shape[1] != counts.shape[1]:
        raise ValueError("Expected finite [conditions, originals] observations")
    clustered = v.mean(0)
    means = (counts @ clustered) / len(clustered)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(mean=float(clustered.mean()), low=float(lo), high=float(hi))


def paired(counts, actual, reference):
    if actual.shape != reference.shape or actual.dtype != bool or reference.dtype != bool:
        raise ValueError("Expected matched boolean arrays")
    delta = (actual.astype(float)-reference) * 100
    summary = interval(counts, delta)
    return dict(gain=int((actual & ~reference).sum()), loss=int((reference & ~actual).sum()),
                delta_pp=summary["mean"], low=summary["low"], high=summary["high"])


def outcomes(hit, original, received, better):
    """Eligible counts include only samples classified correctly before the attack."""
    if not all(a.dtype == bool and a.shape == hit.shape for a in (hit, original, received, better)):
        raise ValueError("All decision masks must have the same shape and bool dtype")
    eligible = original & ~received
    return dict(n=int(hit.size), correct=int(hit.sum()), accuracy=float(hit.mean()*100),
                eligible=int(eligible.sum()), recovered=int((hit & eligible).sum()),
                joint=int((hit & eligible & better).sum()),
                kept=int((hit & original).sum()), lost=int((~hit & original).sum()),
                rescued=int((hit & ~original).sum()), original=int(original.sum()))
