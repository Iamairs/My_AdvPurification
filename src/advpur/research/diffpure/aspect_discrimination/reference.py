"""Input-conditioned, label-free image restoration from training templates only."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from ..bias import box
from .templates import SCALE,crop,check_precision


def mean_images(x,y,membership,bins,classes=10):
    if (len(x)!=len(y) or y.shape!=membership.shape or y.min()<0 or y.max()>=classes
            or membership.min()<0 or membership.max()>=bins):
        raise ValueError("Training image assignment error")
    design = F.one_hot(y*bins+membership,num_classes=classes*bins).float().T
    n = design.sum(1)
    if n.min()<1:
        raise ValueError("Empty group")
    return (design/n[:,None] @ x.flatten(1)).view(classes*bins,*x.shape[1:]).clamp(0,1)


class Restore(nn.Module):
    """Retrieve a soft training image from the observed input and edit the DDIM endpoint."""
    def __init__(self,weights,images,temperature=.1,gain=.25,window=1,cap=8/255,observed=False):
        super().__init__()
        check_precision(weights)
        if (images.shape[0]!=weights.shape[0]*weights.shape[1] or temperature<=0 or
                images.min()<0 or images.max()>1 or not 0<cap<=1 or window not in (1,5)
                or not 0<=gain<=1):
            raise ValueError("Invalid restoration settings")
        self.size = int(weights.shape[-1]**.5)
        self.register_buffer("w",weights.flatten(0,1).double()/SCALE)
        self.register_buffer("images",images.flatten(1))
        self.temperature = temperature
        self.gain = gain
        self.window = window
        self.cap = cap
        self.observed = observed

    def retrieve(self,x):
        if self.observed:
            return x
        raw = crop(x,self.size).double() @ self.w.T
        prob = (raw/self.temperature).softmax(dim=1)
        return (prob.to(self.images.dtype) @ self.images).view_as(x)

    def correct(self,z,reference):
        direction = reference-z
        if self.window>1:
            direction = box(direction,self.window)
        return (z+(self.gain*direction).clamp(-self.cap,self.cap)).clamp(0,1)

    def forward(self,x,z):
        return self.correct(z,self.retrieve(x))


class ReferenceChain(nn.Module):
    def __init__(self,pur,model,restorer):
        super().__init__()
        self.pur = pur
        self.model = model
        self.restorer = restorer

    def forward(self,x):
        from .chain import ddim
        noise,_ = torch.randn_like(x),torch.randn_like(x)
        z = ddim(self.pur,x,noise)
        return self.model(self.restorer(x,z))
