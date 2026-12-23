"""Continuous feature guidance and training-only robust reference assignment."""
import torch
from torch import nn
from torch.nn import functional as F

from .aspect_discrimination.features import encode, unit
from .aspect_discrimination.chain import ddim
from .aspect_discrimination.templates import TemplateClassifier
from .layer_guidance import refine


def train_loss(x, labels, w, anchor, assigned, bins, eps=8/255):
    """Choose one same-class witness per rival, keeping the original azimuth as a regularizer."""
    with torch.no_grad():
        scores = x @ w.T
        penalty = eps*torch.cdist(w,w,p=1)
        same = labels[:,None]*bins+torch.arange(bins,device=w.device)
        cls = torch.arange(len(w),device=w.device)//bins
        positive, negative = [], []
        for ix in torch.arange(len(x),device=x.device).split(128):
            s = scores[ix]
            ids = same[ix]
            lower = s.gather(1,ids)[:,:,None]-s[:,None,:]-penalty[ids]
            bound, winner = lower.max(1)
            rival = bound.masked_fill(labels[ix,None]==cls,torch.inf).argmin(1)
            which = winner.gather(1,rival[:,None])
            positive.append(ids.gather(1,which).squeeze(1))
            negative.append(rival)
    delta = w[torch.cat(positive)]-w[torch.cat(negative)]
    margin = (x*delta).sum(1)-eps*delta.abs().sum(1)
    cost = .1*F.softplus((.3-margin)/.1).mean()
    prior = ((w[assigned]-anchor[assigned])**2).sum(1).mean()
    return cost+.12*prior, margin.detach()


class Continuous(nn.Module):
    """Soft class direction with an agreement-dependent, nonzero update scale."""
    def __init__(self, base, bank, centroids, pur=None, mode="continuous"):
        super().__init__()
        self.base = base
        self.bank = bank
        self.register_buffer("centroids",centroids)
        self.pur = pur
        self.mode = mode

    def edit(self, x, z):
        scores = self.bank(x).float()
        if self.mode == "constant":
            return refine(self.base,z,(scores/.15).softmax(1)@self.centroids,z.new_ones(len(z)))
        if self.mode != "continuous":
            raise ValueError(self.mode)
        # A soft reference without decisions based on the sign of a local certificate.
        prob = (scores/.075).softmax(1)
        target = prob @ self.centroids
        outer = torch.is_grad_enabled()
        for _ in range(4):
            with torch.enable_grad():
                state = z if z.requires_grad else z.detach().requires_grad_()
                deep, logits = encode(self.base,state)
                match = (prob*(logits/2).softmax(1)).sum(1)
                gain = .20+.80*(1-match)
                dist = (unit(deep[-1])-unit(target)).square().sum(1)
                # Penalize a wrong class more than within-class feature mismatch.
                ce = -(prob*F.log_softmax(logits/2,1)).sum(1)
                gradient = torch.autograd.grad((dist+.15*ce).sum(),state,create_graph=outer)[0]
                rms = (gradient.square().mean((1,2,3),keepdim=True)+1e-14).sqrt()
                z = (state-(1.5/255)*gain[:,None,None,None]*torch.tanh(gradient/rms)).clamp(0,1)
            if not outer:
                z = z.detach()
        return z

    def forward(self, x):
        if self.pur is None:
            z = x
        else:
            noise = torch.randn_like(x)
            torch.randn_like(x)  # Keep the original DDIM comparison draws.
            z = ddim(self.pur,x,noise)
        return self.base(self.edit(x,z))
