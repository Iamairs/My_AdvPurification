"""Exact lower witnesses and checked counterexamples for shift-pooled linear templates."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .box_verify import MIX,solve_rival
from .offsets import lattice,integer_distances
from .templates import check_precision


def expand(weights,radius):
    """Embed each shifted template into the same small patch of the original chip."""
    check_precision(weights)
    if radius not in (0,1,2):
        raise ValueError("Unsupported spatial search")
    k,b,d = weights.shape
    size = int(d**.5)
    if size*size!=d:
        raise ValueError("Square kernels required")
    kernel = weights.view(k*b,size,size)
    coords = lattice(radius)
    mat = torch.stack([F.pad(kernel,(radius+dx,radius-dx,radius+dy,radius-dy))
                       for dy,dx in coords]).flatten(0,1).flatten(1)
    ids = (torch.arange(k*b)//b).repeat(len(coords))
    # Exact per-position penalties using the repeated relative translation pattern.
    distances = integer_distances(weights,radius)
    table = torch.empty(len(mat),len(mat),dtype=torch.int32)
    step = len(kernel)
    for i,(dy,dx) in enumerate(coords):
        for j,(sy,sx) in enumerate(coords):
            table[i*step:(i+1)*step,j*step:(j+1)*step] = distances[sy-dy,sx-dx]
    if not torch.equal(table,table.T) or table.diagonal().any():
        raise ValueError("Invalid distance table")
    if int(mat.long().abs().sum(1).max())*MIX*510>=2**63 or int(table.max())>2**25:
        raise ValueError("Unsupported integer magnitudes")
    return mat.long().numpy(),ids.numpy(),table.numpy()


def close_pair(own,opponent,best,lo,hi,guard,limit=32):
    """Add a true-class witness each time it blocks an attempted error."""
    indices = [int(best)]
    iterations = 0
    for _ in range(limit):
        diff = own[indices]-opponent
        status,n,item = solve_rival(diff,lo,hi,guard)
        iterations += n
        if status=="robust":
            # A mixture over a subset is also a valid witness in the complete bank.
            v = item @ diff
            if (item<0).any() or item.sum()!=MIX or np.minimum(v*lo,v*hi).sum()<=guard*MIX:
                raise ValueError("Invalid robust combination")
            return status,iterations,len(indices)
        if status=="open":
            break
        if (item<lo*MIX).any() or (item>hi*MIX).any():
            raise ValueError("Point outside display box")
        raw = np.einsum("ij,j->i",own,item,dtype=np.int64,optimize=False)
        rival = int(opponent @ item)
        i = int(raw.argmax())
        if int(raw[i])+guard*MIX<rival:
            return "error",iterations,len(indices)
        if i in indices:
            raise ValueError("Repeated active witness")
        indices.append(i)
    return "open",iterations,len(indices)


def verify(x,y,score,bank,labels,dist,epsilon,guard):
    """Full per-chip decision. The search offsets share a single perturbation."""
    ties = np.flatnonzero(score==score.max())
    winner = int(ties[labels[ties].argmin()])
    if int(labels[winner])!=int(y):
        return "clean_error",0,0,0
    own_ids = np.flatnonzero(labels==y)
    lower = score[winner]-score-dist[winner].astype(np.int64)*epsilon
    rivals = np.flatnonzero((labels!=y)&(lower<=guard))
    if not len(rivals):
        return "robust",0,0,0
    lo,hi = np.maximum(x-epsilon,0),np.minimum(x+epsilon,255)
    own = bank[own_ids]
    total,solves,active = 0,0,0
    unresolved = False
    for j in rivals[np.argsort(lower[rivals])]:
        total += 1
        bound = score[own_ids]-score[j]-epsilon*dist[own_ids,j].astype(np.int64)
        if bound.max()>guard:
            continue
        status,n,used = close_pair(own,bank[j],bound.argmax(),lo,hi,guard)
        solves += n
        active = max(active,used)
        if status=="error":
            return "error",total,solves,active
        if status=="open":
            unresolved = True
    return ("open" if unresolved else "robust"),total,solves,active
