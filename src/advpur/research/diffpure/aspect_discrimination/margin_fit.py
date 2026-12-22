"""Learn a bank with the worst-case margin of an assigned training template."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .features import unit


def normalize(w):
    return unit(w-w.mean(1,keepdim=True))


def assigned_margin(x,w,y,idx,bins,epsilon):
    """Choose the largest wrong-class violation and differentiate its exact affine bound."""
    if (epsilon<0 or w.shape[0]%bins or not torch.equal(idx//bins,y)
            or idx.min()<0 or idx.max()>=len(w)):
        raise ValueError("Invalid training group")
    with torch.no_grad():
        s = x @ w.T
        if epsilon:
            d = torch.cdist(w,w,p=1)
            s = s+epsilon*d[idx]
        classes = torch.arange(len(w),device=w.device)//bins
        rival = s.masked_fill(y[:,None]==classes[None,:],-torch.inf).argmax(1)
    # Only training supervision uses labels; the rule at inference is still class-wise max.
    difference = w[idx]-w[rival]
    return (x*difference).sum(1)-epsilon*difference.abs().sum(1)


def objective(x,w,anchor,labels,ids,bins,epsilon,gap=.3,temperature=.1,weight=.1):
    margins = assigned_margin(x,w,labels,ids,bins,epsilon)
    cost = temperature*F.softplus((gap-margins)/temperature).mean()
    drift = (w-anchor).square().sum(1).mean()
    return cost+weight*drift,margins.detach(),drift.detach()
