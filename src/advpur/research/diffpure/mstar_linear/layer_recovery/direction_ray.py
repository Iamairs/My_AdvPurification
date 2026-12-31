"""Oracle reachability under a *frozen affine* head, not a pixel-domain edit."""
import torch


def feasible(start, end, truth):
    """Intersection of open half-lines where the ground-truth logit wins strictly."""
    if start.ndim!=2 or start.shape!=end.shape or len(start)!=len(truth):
        raise ValueError("Bad paired logit shapes")
    a, b = start.double(), end.double()
    idx = truth[:, None]
    base = a.gather(1,idx)-a
    slope = (b.gather(1,idx)-b)-base
    base.scatter_(1,idx,1.)
    bound = -base/torch.where(slope==0,1.,slope)
    low = torch.where(slope>0,bound,-torch.inf).amax(1).clamp_min(0.)
    high = torch.where(slope<0,bound,torch.inf).amin(1)
    ok = (low<high)&~((slope==0)&(base<=0)).any(1)
    return ok, ok&(low<1), ok&(high>1)
