"""Single-image post-DDIM adapter and training-only class and direction supervision."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .features import unit


class ImageAdapter(nn.Module):
    """Predict a bounded 32x32 field from the endpoint alone. Start at exact identity."""
    def __init__(self, cap=8/255):
        super().__init__()
        self.cap = cap
        layers = [nn.PixelUnshuffle(4), nn.Conv2d(16,32,3,padding=1), nn.SiLU()]
        for d in (1,2,4,2,1):
            layers += [nn.Conv2d(32,32,3,padding=d,dilation=d), nn.SiLU()]
        out = nn.Conv2d(32,1,1)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.layers = nn.Sequential(*layers,out)

    def forward(self, z):
        field = self.layers((z-.35)*8).tanh()
        return (z+self.cap*F.interpolate(field,size=z.shape[-2:],mode="bilinear",
                                        align_corners=False)).clamp(0,1)


def supervised_contrastive(features, labels, temperature=.1):
    """All same-class non-self items are positive, including the second view."""
    h = unit(features)
    logits = (h @ h.T)/temperature
    mask = torch.eye(len(h),device=h.device,dtype=torch.bool)
    pos = (labels[:,None] == labels[None]) & ~mask
    denom = torch.logsumexp(logits.masked_fill(mask,-torch.inf),dim=1)
    return (denom-(logits*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()


def feature_losses(query, anchors, positive, negative, valid, margin=.20):
    h = unit(query)
    same = 1 - (h*unit(anchors)).sum(1)
    aspect = 1 - (h*unit(positive)).sum(1)
    different = 1 - (h*unit(negative)).sum(1)
    gap = F.relu(aspect-different+margin)
    count = valid.sum().clamp_min(1)
    return same.mean(), (valid*aspect).sum()/count, (valid*gap).sum()/count


def supervised_loss(mode, logits, h, y, ids, teacher, choices, epoch, raw_h=None):
    ce = F.cross_entropy(logits,y)
    zero = ce.new_zeros(())
    own, positive, disc = zero,zero,zero
    if mode == "supcon":
        if raw_h is None:
            raise ValueError("Two trainable views required for supervised contrastive loss")
        disc = supervised_contrastive(torch.cat([h,raw_h]),y.repeat(2))
        aux = .25*disc
    elif mode == "self":
        own = (1-(unit(h)*unit(teacher[ids])).sum(1)).mean()
        aux = 2*own
    elif mode in ("same","near","same_free","near_free"):
        key = mode.split("_")[0]
        neg = "across" if mode.endswith("_free") else "aligned"
        own,positive,disc = feature_losses(h,teacher[ids],teacher[choices[key][epoch,ids]],
                                         teacher[choices[neg][epoch,ids]],choices["valid"][ids])
        aux = 2*(own+positive+disc)
    elif mode in ("ce","raw","clean"):
        aux = zero
    else:
        raise ValueError(mode)
    return ce+aux, torch.stack([ce,own,positive,disc]).detach()
