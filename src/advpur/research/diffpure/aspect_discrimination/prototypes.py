"""Training-only partitions and differentiable cosine decision rules for MSTAR."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .features import unit


def sectors(degrees, count):
    """Assign angles to equally spaced centers, including a sector around zero."""
    if count < 1 or not torch.isfinite(degrees).all():
        raise ValueError("Invalid sectors")
    return (degrees.double()*(count/360.)+.5).floor().long().remainder(count)


def cluster(h, count, rng, iterations=25):
    """Spherical k-means with farthest-first seeding, using a small per-class Gram matrix."""
    n = len(h)
    if n < count or count < 1:
        raise ValueError("Not enough examples")
    gram = h @ h.T
    first = int(torch.randint(n,(),generator=rng))
    chosen = [first]
    best = gram[:,first]
    while len(chosen) < count:
        j = int(best.argmin())
        if j in chosen:
            raise ValueError("Not enough distinct features")
        chosen.append(j)
        best = torch.maximum(best,gram[:,j])
    groups = gram[:,chosen].argmax(1)
    for _ in range(iterations):
        a = F.one_hot(groups,count).to(h.dtype)
        if not a.any(0).all():
            raise ValueError("Empty appearance cluster")
        # Cosine between each chip and the unit-normalized sum in each cluster.
        numerator = gram @ a
        scale = (a*numerator).sum(0).clamp_min(1e-12).sqrt()
        updated = (numerator/scale).argmax(1)
        if torch.equal(groups,updated):
            break
        groups = updated
    return groups


@torch.no_grad()
def build_bank(features, records, kind, bins, seed=0, classes=10):
    """Return a padded class x prototype x feature tensor and the membership of each chip."""
    if not records or any(r["split"]!="train" for r in records):
        raise ValueError("Only train chips may enter the bank")
    if len(features)!=len(records) or len({r["sample"] for r in records})!=len(records):
        raise ValueError("Unmatched or duplicate bank rows")
    if features.ndim!=2 or not torch.isfinite(features).all() or (features.norm(dim=1)<1e-8).any():
        raise ValueError("Invalid teacher vectors")
    y = torch.tensor([int(r["label"]) for r in records])
    if y.min()<0 or y.max()>=classes or (torch.bincount(y,minlength=classes)==0).any():
        raise ValueError("Incomplete training classes")
    angles = torch.tensor([float(r["az"]) for r in records],dtype=torch.float64)
    h = unit(features.cpu())
    rng = torch.Generator().manual_seed(seed)
    slots = int(torch.bincount(y).max()) if kind=="gallery" else (1 if kind=="mean" else bins)
    centers = torch.zeros(classes,slots,h.shape[1],dtype=h.dtype)
    counts = torch.zeros(classes,slots,dtype=torch.long)
    membership = torch.empty_like(y)
    for cls in range(classes):
        mask = y==cls
        v = h[mask]
        if kind=="mean":
            idx = torch.zeros(len(v),dtype=torch.long)
        elif kind=="gallery":
            idx = torch.arange(len(v))
        elif kind in ("angle","shuffle"):
            idx = sectors(angles[mask],bins)
            if kind=="shuffle":
                idx = idx[torch.randperm(len(v),generator=rng)]
        elif kind=="cluster":
            idx = cluster(v,bins,rng)
        else:
            raise ValueError(kind)
        sizes = torch.bincount(idx,minlength=slots)
        if kind!="gallery" and not sizes.all():
            raise ValueError("Empty prototype")
        centers[cls] = unit(F.one_hot(idx,slots).to(h.dtype).T @ v)
        counts[cls] = sizes
        membership[mask] = idx
    if not torch.equal(counts.sum(1),torch.bincount(y)):
        raise ValueError("Incorrect bank size")
    return centers,counts,membership


def representation(base, x, layer):
    """Reuse the trained normalization once and retain the spatial grid only when specified."""
    m = base.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(base.normalize(x)))))
    h = m.layer3(m.layer2(m.layer1(h)))
    if layer=="l3s":
        return F.adaptive_avg_pool2d(h,(4,4)).flatten(1)
    if layer=="l3":
        return m.avgpool(h).flatten(1)
    if layer=="l4":
        return m.avgpool(m.layer4(h)).flatten(1)
    raise ValueError(layer)


def logits(query, centers, counts, temperature=.005, pooling="soft"):
    """Pool per class. Empty padding on an unequal-size gallery never contributes."""
    if temperature<=0 or pooling not in ("soft","max"):
        raise ValueError("Invalid readout")
    similarity = unit(query) @ centers.flatten(0,1).T
    scaled = similarity.view(len(query),*counts.shape)/temperature
    scaled = scaled.masked_fill(counts[None]==0,-torch.inf)
    if pooling=="max":
        return scaled.max(2).values
    return torch.logsumexp(scaled,2)-(counts>0).sum(1).to(query.dtype).log()


class PrototypeClassifier(nn.Module):
    """Only the incoming image is supplied at inference time."""
    def __init__(self, base, layer, centers, counts, temperature=.005, pooling="soft"):
        super().__init__()
        if counts.shape!=centers.shape[:2] or (counts.sum(1)==0).any() or (counts<0).any():
            raise ValueError("Malformed gallery")
        self.base = base
        self.layer = layer
        self.temperature = temperature
        self.pooling = pooling
        self.register_buffer("centers",centers)
        self.register_buffer("counts",counts)

    def forward(self,x):
        return logits(representation(self.base,x,self.layer),self.centers,self.counts,
                      self.temperature,self.pooling)
