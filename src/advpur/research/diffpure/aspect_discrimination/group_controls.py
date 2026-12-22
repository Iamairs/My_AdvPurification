"""Metadata-free spherical clustering, including balanced assignment controls."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def partition(gram,count,mode,seed,starts=12,steps=30,target=None):
    """Select restarts on mean within-class training cosine alone."""
    if mode not in ("kpp","balanced","matched"):
        raise ValueError(mode)
    n = len(gram)
    if gram.shape!=(n,n) or not torch.isfinite(gram).all() or not count<=n or count<=1:
        raise ValueError("Invalid similarities")
    if mode=="matched":
        if target.shape!=(count,) or target.sum()!=n or not (target>0).all():
            raise ValueError("Invalid size constraints")
    if mode=="balanced":
        target = torch.tensor([n//count+(i<n%count) for i in range(count)])
    balanced = mode!="kpp"
    if balanced:
        from scipy.optimize import linear_sum_assignment
        slots = torch.arange(count).repeat_interleave(target)
    rng = torch.Generator().manual_seed(int(seed))
    best = None
    for _ in range(starts):
        # Spherical k-means++ uses squared Euclidean distances 2(1-cos).
        j = int(torch.randint(n,(),generator=rng))
        init = [j]
        sim = gram[:,j]
        while len(init)<count:
            d = (1-sim).clamp_min(0)
            d[init] = 0
            if d.sum()<=0:
                raise ValueError("Not enough distinct chips")
            j = int(torch.multinomial(d,1,generator=rng))
            sim = torch.maximum(sim,gram[:,j])
            init.append(j)
        sims = gram[:,init]
        prev = None
        for it in range(steps):
            if balanced:
                _,cols = linear_sum_assignment(-sims[:,slots].numpy())
                idx = slots[torch.as_tensor(cols)]
            else:
                idx = sims.argmax(1)
            if prev is not None and torch.equal(idx,prev):
                break
            a = F.one_hot(idx,count).to(gram.dtype)
            if not a.any(0).all():
                raise ValueError("Empty cluster")
            s = gram @ a
            norms = (s*a).sum(0).clamp_min(1e-12).sqrt()
            sims = s/norms
            prev = idx
        if balanced and not torch.equal(torch.bincount(idx,minlength=count),target):
            raise AssertionError("Changed size constraint")
        compactness = float(norms.sum())/n
        if best is None or compactness>best[0]:
            best = (compactness,idx)
    return best[1]
