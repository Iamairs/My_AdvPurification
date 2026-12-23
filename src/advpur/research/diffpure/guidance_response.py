"""Counterfactual edit directions and observable reliability features for the frozen reader."""
import torch
from torch import nn
from torch.nn import functional as F

from .continuous_guidance import Continuous, encode, unit
from .aspect_discrimination.templates import crop


def top_gap(v):
    a, b = v.topk(2,dim=1).values.unbind(1)
    return a-b


def rms(x):
    return x.flatten(1).square().mean(1).sqrt()


def blend(z, proposal, weight):
    return torch.lerp(z, proposal, weight[:,None,None,None])


def match_energy(z, delta, reference):
    """Match post-clipping RMS by bisection. Offline diagnostic only."""
    low = torch.zeros_like(reference)
    high = torch.ones_like(reference)*32
    for _ in range(22):
        mid = (low+high)*.5
        trial = (z+delta*mid[:,None,None,None]).clamp(0,1)
        small = rms(trial-z) < reference
        low, high = torch.where(small,mid,low), torch.where(small,high,mid)
    out = (z+delta*high[:,None,None,None]).clamp(0,1)
    if (rms(out-z)-reference).abs().max()>2e-6:
        raise ValueError("Unmatched energy")
    return out


class Response(Continuous):
    def __init__(self, base, bank, centroids, local, pur=None):
        super().__init__(base, bank, centroids, pur)
        self.register_buffer("local",local)
        self.register_buffer("distance",torch.cdist(bank.weight.flatten(0,1).cpu(),
                                                    bank.weight.flatten(0,1).cpu(),p=1))

    def reference(self,x):
        flat = crop(x,self.bank.size).double() @ self.bank.weight.flatten(0,1).T
        scores = flat.view(len(x),*self.bank.weight.shape[:2])
        cls = scores.max(2).values.float()
        p = (cls/.075).softmax(1)
        return flat, cls, p, top_gap(p).square()

    def direction(self, x, z, kind="both", prob=None):
        if kind=="both" and prob is None:
            return self.edit(x,z)
        if kind not in ("feature","ce","local","both"):
            raise ValueError(kind)
        flat, _, p, _ = self.reference(x)
        if prob is not None:
            p = prob
        target = p @ self.centroids
        if kind=="local":
            slots = flat.view(len(x),*self.local.shape[:2]).float()
            alpha = (slots/.15).softmax(2)*p[:,:,None]
            target = alpha.flatten(1) @ self.local.flatten(0,1)
        outer = torch.is_grad_enabled()
        for _ in range(4):
            with torch.enable_grad():
                state = z if z.requires_grad else z.detach().requires_grad_()
                h, logit = encode(self.base,state)
                gain = 1-.8*(p*(logit/2).softmax(1)).sum(1)
                loss = (unit(h[-1])-unit(target)).square().sum(1)
                ce = -(p*F.log_softmax(logit/2,1)).sum(1)
                if kind=="ce":
                    loss = ce
                elif kind!="feature":
                    loss = loss+.15*ce
                grad = torch.autograd.grad(loss.sum(),state,create_graph=outer)[0]
                scale = (grad.square().mean((1,2,3),keepdim=True)+1e-14).sqrt()
                z = (state-(1.5/255)*gain[:,None,None,None]*torch.tanh(grad/scale)).clamp(0,1)
            if not outer:
                z = z.detach()
        return z

    def observe(self,x,z,proposal):
        flat, scores, p, weight = self.reference(x)
        winner = flat.argmax(1)
        lower = flat.gather(1,winner[:,None])-flat-self.distance[winner]*(8/255)
        same = torch.arange(flat.shape[1],device=x.device)[None]//self.local.shape[1] == (winner//self.local.shape[1])[:,None]
        bound = lower.masked_fill(same,torch.inf).amin(1).float()
        outer = torch.is_grad_enabled()
        with torch.enable_grad():
            state = z if z.requires_grad else z.detach().requires_grad_()
            h, logits = encode(self.base,state)
            a = p.argmax(1)
            b = logits.masked_fill(F.one_hot(a,logits.shape[1]).bool(),-torch.inf).argmax(1)
            pair = logits.gather(1,torch.stack([a,b],1))
            contrast = pair[:,0]-pair[:,1]
            grad = torch.autograd.grad(contrast.sum(),state,create_graph=outer)[0]
        q = (logits/2).softmax(1)
        cosine = unit(h[-1]) @ unit(self.centroids).T
        derivative = (grad*(proposal-z)).flatten(1).sum(1)
        v = torch.stack([top_gap(scores),weight,bound,top_gap(q),(q*p).sum(1),contrast,
                         cosine.gather(1,a[:,None]).squeeze(1),cosine.gather(1,b[:,None]).squeeze(1),
                         derivative,rms(proposal-z)*255],1)
        return v, logits, scores


class Controller(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.register_buffer("mean",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))
        self.predict = (nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,3))
                        if hidden else nn.Linear(dim,3))

    def forward(self,v):
        return self.predict((v[:,:len(self.mean)]-self.mean)/self.scale)

    def gain(self,v):
        # Compare rescue and harm probabilities. With no evidence retain the v2 prior.
        p = self(v).softmax(1)
        return (p[:,1]+.01*v[:,1])/(p[:,1]+p[:,2]+.01)
