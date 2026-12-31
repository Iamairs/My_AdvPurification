"""AGDM conditional score and optional low-resolution SAR comparisons."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .reference import read


@dataclass(frozen=True)
class Policy:
    scale: float = 1.
    category: str = "current"
    feature: bool = True
    late: bool = False
    gate: str = "fixed"
    multi: bool = False
    sar: str = "none"

    def __post_init__(self):
        if self.category not in ("current", "reference", "none") or self.scale < 0:
            raise ValueError("Invalid category or guide strength")
        if self.sar not in ("contrast", "edge", "both", "none"):
            raise ValueError("Unknown structural term")
        if self.gate not in ("fixed", "maxp") and not self.multi:
            raise ValueError("Reliability controls require the same multi-view reference")


def schedule(level, policy, plan):
    """Use the level count from the paper (1 through T), not the tensor index."""
    if not 1 <= level <= plan["levels"]:
        raise ValueError("Invalid diffusion level")
    if not policy.late:
        return policy.scale
    return policy.scale/(1+math.exp((level-plan["t_gate"])/plan["tau"]))


def structure(x, mode):
    """Normalize each signed coarse map separately. No template or target location."""
    if mode == "none":
        return x.new_empty((len(x), 0))
    log_image = torch.log1p(255*x)
    maps = []
    for stride in (4, 8):
        u = F.avg_pool2d(log_image, stride, stride)
        if mode in ("contrast", "both"):
            local = u-F.avg_pool2d(u, 3, 1, 1, count_include_pad=False)
            maps.append(F.normalize(local.flatten(1), dim=1, eps=1e-5))
        if mode in ("edge", "both"):
            gx = u[:, :, :, 1:]-u[:, :, :, :-1]
            gy = u[:, :, 1:, :]-u[:, :, :-1, :]
            edge = torch.cat((gx.flatten(1), gy.flatten(1)), 1)
            maps.append(F.normalize(edge, dim=1, eps=1e-5))
    return torch.cat(maps, 1)/math.sqrt(len(maps))


def components(net, state, prob, h, coarse, policy):
    image = ((state+1)*.5).clamp(0, 1)
    logits, feature = read(net, image)
    logp = logits.log_softmax(1)
    # The current top class is held fixed locally. Argmax boundaries have no derivative.
    if policy.category == "current":
        category = logp.gather(1, logp.argmax(1, keepdim=True)).squeeze(1)
    elif policy.category == "reference":
        category = (prob*logp).sum(1)
    else:
        category = logits[:, 0]*0.
    if policy.feature:
        feature_score = F.cosine_similarity(feature, h, dim=1)-1.
    else:
        feature_score = torch.zeros_like(category)
    if policy.sar != "none":
        sar = -.5*(structure(image, policy.sar)-coarse).square().sum(1)
    else:
        sar = torch.zeros_like(category)
    return category, feature_score, sar, logits


def conditional_score(net, state, prob, h, coarse, policy, beta, *, outer):
    """Partial derivative wrt this state. Keep reference dependencies for the outer VJP."""
    with torch.enable_grad():
        current = state if outer else state.detach().requires_grad_(True)
        c, f, sar, _ = components(net, current, prob, h, coarse, policy)
        grad, = torch.autograd.grad((c+f+beta*sar).sum(), current, create_graph=outer)
    return grad
