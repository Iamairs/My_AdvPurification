"""Max-linear template evaluation on a small search window and a sufficient robustness test."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .templates import SCALE, check_precision


def lattice(radius):
    return [(i,j) for i in range(-radius,radius+1) for j in range(-radius,radius+1)]


def windows(x,size,radius):
    if (x.ndim!=4 or x.shape[1]!=1 or x.shape[-1]!=x.shape[-2]
            or x.shape[-1]<size+2*radius or (x.shape[-1]-size)%2 or radius<0):
        raise ValueError("Invalid image or search radius")
    k = (x.shape[-1]-size)//2
    sub = x[:,:,k-radius:k+size+radius,k-radius:k+size+radius]
    return F.unfold(sub,kernel_size=size).transpose(1,2)


class WindowClassifier(nn.Module):
    def __init__(self,weights,radius):
        super().__init__()
        check_precision(weights)
        self.size = int(weights.shape[-1]**.5)
        if self.size**2!=weights.shape[-1] or not isinstance(radius,int) or radius<0:
            raise ValueError("Bank shape mismatch")
        self.radius = radius
        self.register_buffer("weight",weights.double()/SCALE)

    def forward(self,x):
        patches = windows(x,self.size,self.radius)
        score = patches.double() @ self.weight.flatten(0,1).T
        values = score.view(len(x),len(lattice(self.radius)),*self.weight.shape[:2])
        return values.amax((1,3))


def integer_distances(weights,radius):
    """Per true/rival pair, compute the exact L1 penalty in the shared image lattice."""
    check_precision(weights)
    w = weights.flatten(0,1)
    size = int(w.shape[1]**.5)
    if size*size!=w.shape[1] or radius<0:
        raise ValueError("Invalid template side")
    kernels = w.view(-1,size,size).double()
    out = {}
    pad = radius*2
    center = F.pad(kernels,(pad,pad,pad,pad)).flatten(1)
    for a,b in lattice(2*radius):
        if (-a,-b) in out:
            out[a,b] = out[-a,-b].T
            continue
        other = F.pad(kernels,(pad+b,pad-b,pad+a,pad-a)).flatten(1)
        out[a,b] = torch.cdist(center,other,p=1).long()
    return out


def evaluate_lattice(x,y,weights,radius,query_radius,distances,budget=8):
    """Use the best clean true-class witness against *all* rival templates and shifts."""
    if (x.dtype!=torch.long or x.min()<0 or x.max()>255 or not isinstance(budget,int)
            or not 0<=budget<=255):
        raise ValueError("Expected integer gray values and budget")
    size = int(weights.shape[-1]**.5)
    k,bins,_ = weights.shape
    flat = weights.flatten(0,1).double()
    positions = lattice(radius)
    queries = lattice(query_radius)
    span = radius+query_radius
    positions_all = {v:i for i,v in enumerate(lattice(span))}
    raw = windows(x.double(),size,span)
    s = (raw @ flat.T).long()
    labels = torch.arange(k).repeat_interleave(bins)
    full_mask = (labels[None]==y[:,None])
    hits,bounds = [],[]
    for u,v in queries:
        indices = [positions_all[a+u,b+v] for a,b in positions]
        logits = s[:,indices,:]
        winner = logits.flatten(1).argmax(1)
        hits.append((winner%len(flat))//bins==y)
        good = logits.masked_fill(~full_mask[:,None],-10**14).flatten(1)
        best,order = good.max(1)
        template = order%len(flat)
        offset = order//len(flat)
        lower = torch.empty_like(best)
        for i,(a,b) in enumerate(positions):
            subset = torch.where(offset==i)[0]
            if len(subset)==0:
                continue
            selected = template[subset]
            # Penalties use relative kernel translations; each direction is part of the candidate set.
            norm = torch.stack([distances[c-a,d-b][selected] for c,d in positions],dim=1)
            rival = logits[subset]+budget*norm
            highest = rival.masked_fill(full_mask[subset,None],-10**14).amax((1,2))
            lower[subset] = best[subset]-highest
        bounds.append(lower)
    return torch.stack(hits,1),torch.stack(bounds,1)
