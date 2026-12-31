"""Label-free image operations and separate paired, offline displacement scores."""
import torch
import torch.nn.functional as F

from .observation import blur_rgb


def offset(y, delta, rms=3.):
    """Common pre-clipping per-image RMS in 0..255 gray units."""
    size = delta.square().mean((1, 2, 3), keepdim=True).sqrt()
    return (y+delta*(rms/255)/size.clamp_min(1.e-8)).clamp(0,1)


def images(views, independent):
    a, y = views[0], views[20]
    if a.shape!=independent.shape:
        raise ValueError("Expected an independent field per input")
    blur = blur_rgb(a, 1)
    return dict(raw=a, first=views[1], step05=views[5], step10=views[10], step15=views[15],
                final=y, zero10=views[-1], blur=blur, half=(y+.5*(y-a)).clamp(0,1),
                forward=offset(y,y-a), reverse=offset(y,a-y), random=offset(y,independent),
                low=offset(y,views[-1]-a), smooth=offset(y,blur-a))


def vectors(x, a, y):
    """Columns use the same input origin. Only true nonzero displacements have an angle."""
    target, change = (x-a).flatten(1), (y-a).flatten(1)
    j, k = target.norm(dim=1), change.norm(dim=1)
    return dict(valid=(j>1.e-8)&(k>1.e-8), cosine=F.cosine_similarity(change,target),
                closer=(x-y).flatten(1).norm(dim=1)<j,
                donor=F.cosine_similarity(change,(x.roll(10,0)-a).flatten(1)))


def ray(a, y, label):
    """Intersect strict inequalities per competing logit. Requires ground truth for diagnosis."""
    raw, end = a.double(), y.double()
    col = label[:,None]
    start = raw.gather(1,col)-raw
    rate = end.gather(1,col)-end-start
    start.scatter_(1,col,1.)
    cut = -start/rate.masked_fill(rate==0,1.)
    lo = cut.masked_fill(rate<=0,-torch.inf).amax(1).clamp_min(0.)
    hi = cut.masked_fill(rate>=0,torch.inf).amin(1)
    valid = (hi>lo)&~((rate==0)&(start<=0)).any(1)
    return valid&(lo<1), valid&(hi>1)
