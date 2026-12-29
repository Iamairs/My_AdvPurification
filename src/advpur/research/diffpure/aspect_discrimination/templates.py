"""Centered, quantized train templates and bounds in the original [0,1] pixel space."""
from __future__ import annotations

import torch
from torch import nn

from .features import unit
from .prototypes import build_bank

SCALE = 32768
GUARD = 1e-5


def crop(x,size):
    if (x.ndim!=4 or x.shape[1]!=1 or x.shape[2]!=x.shape[3]
            or not 0<size<=x.shape[2] or (x.shape[2]-size)%2):
        raise ValueError("Expected a centered square crop of a single-channel chip")
    k = (x.shape[2]-size)//2
    return x[:,:,k:k+size,k:k+size].flatten(1)


def centered(x,size):
    v = crop(x,size)
    return v-v.mean(1,keepdim=True)


def shrink(v,threshold):
    """Dimensionless threshold in RMS units of a unit-norm template."""
    if threshold<0:
        raise ValueError("Negative threshold")
    w = v.sign()*(v.abs()-threshold/(v.shape[-1]**.5)).relu()
    return unit(w-w.mean(dim=-1,keepdim=True))


def quantize(w):
    """Use largest-remainder rounding with exactly zero integer DC component."""
    w = w.double()
    scaled = (w-w.mean(1,keepdim=True))*SCALE
    lo = scaled.floor()
    missing = -lo.long().sum(1)
    if missing.min()<0 or missing.max()>w.shape[1] or not torch.isfinite(w).all():
        raise ValueError("Unrepresentable coefficients")
    order = (scaled-lo).argsort(dim=1,descending=True,stable=True)
    ranks = torch.arange(w.shape[1],device=w.device)[None]
    plus = torch.zeros_like(lo).scatter_(1,order,(ranks<missing[:,None]).to(lo.dtype))
    result = (lo+plus).int()
    if (result.sum(1)!=0).any() or (result.abs().sum(1)==0).any():
        raise ValueError("Zero or biased integer template")
    return result


@torch.no_grad()
def make_weights(x,records,size,kind,bins,seed,threshold,classes=10):
    h = centered(x,size)
    centers,counts,membership = build_bank(h,records,kind,bins,seed,classes)
    if not (counts>0).all():
        raise ValueError("Use equal numbers of centers per class")
    w = shrink(centers.flatten(0,1),threshold)
    if (w.norm(dim=1)<.9).any():
        raise ValueError("Degenerate template")
    shape = centers.shape
    quant = quantize(w).view(shape)
    return dict(weights=quant,counts=counts,membership=membership)


class TemplateClassifier(nn.Module):
    """Per-class maximum of affine scores. No query metadata or purification needed."""
    def __init__(self,weights):
        super().__init__()
        self.size = int(weights.shape[-1]**.5)
        if (weights.ndim!=3 or self.size**2!=weights.shape[-1] or weights.shape[0]<2
                or weights.dtype!=torch.int32 or (weights.sum(-1)!=0).any()
                or (weights.abs().sum(-1)==0).any()):
            raise ValueError("Malformed integer bank")
        self.register_buffer("weight",weights.double()/SCALE)

    def forward(self,x):
        # No per-query normalization. This preserves a linear function on the input crop.
        flat = crop(x,self.size).double()
        scores = flat @ self.weight.flatten(0,1).T
        return scores.view(len(x),*self.weight.shape[:2]).max(2).values


class BoundedFusion(nn.Module):
    """One optional bounded contribution from a stochastic classifier on the same image."""
    def __init__(self,templates,chain,amplitude=.1):
        super().__init__()
        if not 0<=amplitude<=1:
            raise ValueError("Invalid probability bound")
        self.templates = templates
        self.chain = chain
        self.amplitude = amplitude

    def forward(self,x):
        p = self.chain(x).double().softmax(dim=1)
        return self.templates(x)+self.amplitude*p


def to_pixels(x,size):
    """Reject data not drawn directly from the pinned 8-bit clean inputs."""
    raw = crop(x,size).double()*255
    if (not torch.isfinite(raw).all() or raw.min()<0 or raw.max()>255
            or (raw-raw.round()).abs().max()>1e-5):
        raise ValueError("Expected original 8-bit image")
    return raw.round().long()


def check_precision(weights):
    """Float64 integer dot products below 2**53 are exact; bound input and accumulation error."""
    if weights.dtype!=torch.int32 or weights.ndim!=3 or not (weights.sum(-1)==0).all():
        raise ValueError("Expected zero-sum quantized templates")
    l1 = int(weights.long().abs().sum(-1).max())
    dim = weights.shape[2]
    # Two template scores and the distance penalty, with gray levels in [0,255].
    if l1*4*255>=2**53 or dim>10000 or l1*2/SCALE*(2**-24+2*dim*2**-52)>GUARD:
        raise ValueError("Insufficient precision guard")


def integer_margins(pixels,y,weights,radii=(4,8,12),batch=32):
    """min over non-y rivals of max over y witnesses of worst pairwise score difference.

    Units are 1/(255*SCALE). Ignoring [0,1] clipping yields a conservative lower bound.
    The returned single-witness variant uses only the clean winner among true templates.
    """
    if (pixels.ndim!=2 or pixels.dtype!=torch.long or pixels.shape[1]!=weights.shape[2]
            or pixels.min()<0 or pixels.max()>255 or not radii or batch<1
            or y.shape!=(len(pixels),) or y.dtype!=torch.long or y.min()<0 or y.max()>=len(weights)
            or any(not isinstance(r,int) or not 0<=r<=255 for r in radii)):
        raise ValueError("Invalid labels, images or radii")
    check_precision(weights)
    k,b,d = weights.shape
    w = weights.view(-1,d).double()
    scores = (pixels.double() @ w.T).long().view(len(y),k,b)
    dist = torch.cdist(w,w,p=1).long().view(k,b,k,b)
    result = {r:torch.empty(len(y),dtype=torch.long) for r in radii}
    single = {r:torch.empty(len(y),dtype=torch.long) for r in radii}
    for cls in range(k):
        rival = torch.arange(k)!=cls
        norm = dist[cls,:,rival,:].reshape(b,-1)
        for ids in torch.where(y==cls)[0].split(batch):
            if len(ids)==0:
                continue
            good = scores[ids,cls]
            other = scores[ids][:,rival].flatten(1)
            diff = good[:,:,None]-other[:,None,:]
            best = good.argmax(1)
            for radius in radii:
                bound = diff-radius*norm
                result[radius][ids] = bound.amax(1).amin(1)
                single[radius][ids] = bound[torch.arange(len(ids)),best].amin(1)
    if any((result[r]<single[r]).any() for r in radii):
        raise AssertionError("Changing witnesses cannot reduce the lower bound")
    return scores.amax(2),result,single


def certified(margins,amplitude=0.):
    if margins.dtype!=torch.long or not 0<=amplitude<=1:
        raise ValueError("Unexpected margin units")
    return margins.double() > (amplitude+GUARD)*255*SCALE
