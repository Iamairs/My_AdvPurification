"""Linear decisions and matched-pair geometry. Fit on training data only, in double precision."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .. import first_geometry as fg

def ridge(x, labels, penalty=fg.PENALTY):
    """Dual form for VGG/MobileNet. Coefficients are returned in native input units."""
    if (x.ndim != 2 or x.shape[0] != len(labels) or labels.ndim != 1 or penalty <= 0
            or not torch.isfinite(x).all() or not (labels.bincount(minlength=10) > 0).all()):
        raise ValueError("Need finite training descriptors with all ten categories")
    a = x.double()
    mu = a.mean(0)
    scale = a.std(0, unbiased=False).clamp_min(1.e-5)*math.sqrt(a.size(1))
    z = (a-mu)/scale
    y = F.one_hot(labels, 10).double()
    y0 = y-y.mean(0)
    if z.size(1) > z.size(0):
        gram = z @ z.T
        gram.diagonal().add_(penalty)
        w = z.T @ torch.linalg.solve(gram, y0)
    else:
        gram = z.T @ z
        gram.diagonal().add_(penalty)
        w = torch.linalg.solve(gram, z.T @ y0)
    w = w/scale[:,None]
    return w, y.mean(0)-mu @ w


def fit(x, labels, *, alt=None, pgd=None, diagnostics=False):
    z = x.double()
    centers = torch.stack([z[labels == i].mean(0) for i in range(10)])
    separation = float(torch.pdist(centers).mean())
    if not math.isfinite(separation) or separation <= 0:
        raise ValueError("Collapsed clean representation")
    probes = {"probe": ridge(z, labels)}
    if diagnostics:
        shuffled = torch.randperm(len(z), generator=torch.Generator().manual_seed(134112))
        probes.update(weak_reg=ridge(z, labels, .01), strong_reg=ridge(z, labels, 1.),
                      permuted=ridge(z, labels[shuffled]))
    if alt is not None:
        probes["alternate"] = ridge(*alt)
    if pgd is not None:
        probes["pgd_probe"] = ridge(pgd, labels)
    return dict(mean=z.mean(0), centers=centers, separation=separation, heads=probes,
                within=float((z-centers[labels]).norm(dim=1).mean()))


def scores(x, model):
    return fg.scores(model["heads"]["probe"], x)


def decisions(x, model, raw, fc):
    """Final-layer alternatives; fc logits themselves are always computed by the real classifier."""
    z = x.double()
    ys = {k: fg.scores(v, z) for k,v in model["heads"].items()}
    ys["raw_probe"] = scores(z, raw)
    ys["centered"] = fg.scores(fc, z-model["mean"]+raw["mean"])
    ys["center"] = z@model["centers"].T-.5*model["centers"].square().sum(1)
    if any(v.shape != (len(z),10) or not torch.isfinite(v).all() for v in ys.values()):
        raise ValueError("Bad diagnostic logits")
    return ys


def margins(logits, y):
    if logits.shape != (len(y), 10):
        raise ValueError("Unpaired score vectors")
    rivals = ~F.one_hot(y, 10).bool()
    return (logits.gather(1, y[:,None])-logits)[rivals].view(len(y),9)


def movement(clean, other, model, y):
    """Compare same-chip displacement to training class spacing and to the exact affine margins."""
    a, b = clean.double(), other.double()
    if a.ndim != 2 or a.shape != b.shape or len(a) != len(y):
        raise ValueError("Misaligned features")
    logits = scores(a, model)
    after = scores(b, model)
    gap = margins(logits, y)
    gap_after = margins(after, y)
    ok = gap.min(1).values > 0
    pressure = torch.zeros(len(y), dtype=torch.double)
    pressure[ok] = (1-gap_after[ok]/gap[ok]).amax(1)
    if not torch.equal(pressure[ok] < 1, gap_after[ok].amin(1) > 0):
        raise ValueError("Crossing does not match the multiclass margin")
    length = (b-a).norm(dim=1)
    # A feature-space change along the normal to class c vs j can directly consume their gap.
    w, _ = model["heads"]["probe"]
    coefficient = (w.T[y][:,None,:]-w.T[None,:,:]).norm(dim=-1)
    coeff = coefficient[~F.one_hot(y, 10).bool()].view(len(y), 9).clamp_min(1.e-12)
    clean_dist = (gap/coeff).amin(1)
    # Cosine to the most damaging boundary (the one losing the largest fraction of its gap).
    j = (1-gap_after/gap.clamp_min(1.e-15)).argmax(1, keepdim=True)
    cos = ((gap-gap_after)/(length[:,None]*coeff).clamp_min(1.e-15)).gather(1, j).flatten()
    return dict(ok=ok, crossed=ok & (gap_after.amin(1) <= 0), pressure=pressure, length=length,
                relative=length/model["separation"], clean_gap=gap.amin(1), gap=gap_after.amin(1),
                clean_dist=clean_dist, harmful_cos=cos.clamp(-1, 1), logit_shift=(after-logits).norm(dim=1),
                same=after.argmax(1) == logits.argmax(1))


def paired_features(clean, attacked, reference, y):
    """Offline controls. Same labels and fixed readout, different instance residuals."""
    adv = scores(attacked, reference)
    anchor = scores(clean, reference)
    difference = adv-anchor
    result = dict(actual=adv, reversed=anchor-difference)
    if not torch.equal(y, torch.arange(len(y))%10) or len(y) < 20:
        raise ValueError("Expected interleaved class-balanced sample")
    result["same_class"] = anchor+difference.roll(10, 0)
    result["other_class"] = anchor+difference.roll(1, 0)
    result["without_chip"] = scores(reference["mean"].expand_as(clean), reference)+difference
    return result


def direction_controls(clean, attacked, frozen, model):
    """Match descriptor displacements in the very same feature basis. No output image claimed."""
    real = attacked.double()-clean.double()
    fixed = frozen.double()-clean.double()
    a, b = fg.equal_length(real, fixed)
    anchor = clean.double()
    return {k: scores(anchor+v, model) for k,v in
            (("actual", real), ("frozen", fixed), ("short_actual", a), ("short_frozen", b),
             ("short_reversed", -a))}


def encode(pred):
    if pred.ndim != 1 or (pred < 0).any() or (pred > 9).any():
        raise ValueError("Invalid labels")
    return "".join(str(int(k)) for k in pred)


def decode(text):
    return torch.tensor([int(c) for c in text], dtype=torch.long)
