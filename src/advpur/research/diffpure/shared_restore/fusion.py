"""Spatially unrestricted corrections and controls for a shared diffusion backbone."""
import torch
from torch.nn import functional as F

from .. import layer_guidance
from ..reference_mechanism.conditioned import guide_from_reference


def certainty(logits, temperature=1.):
    if temperature <= 0 or logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("Temperature and class dimension must be valid")
    pair = (logits/temperature).softmax(1).topk(2, 1).values
    return (pair[:, 0]-pair[:, 1]).square()[:, None, None, None]


def shrink(base, proposal, scores, temperature=1.):
    """Use the predicted feature's class gap, without a template or known target."""
    return base+certainty(scores, temperature)*(proposal-base)


def late(model, x, noise, target):
    return guide_from_reference(model.purifier, model.classifier, x, noise, target, "B3")


def local_mean(x, width):
    if width % 2 == 0:
        raise ValueError("Choose an odd filter width")
    # Reflect padding implemented with index selection to work in deterministic CUDA mode.
    def reflect(n):
        pos = torch.arange(-(width//2), n+width//2, device=x.device)
        return torch.where(pos < n, pos.abs(), 2*(n-1)-pos)
    extended = x.index_select(-2, reflect(x.size(-2))).index_select(-1, reflect(x.size(-1)))
    return F.avg_pool2d(extended, width, stride=1)


def partial_detail(base, observation, amount, width=5):
    """Restore observed detail at wavelengths below the given box-filter scale."""
    residual = observation-base
    return (base+amount*(residual-local_mean(residual, width))).clamp(0, 1)


def fit_target(net, base, target, steps=10, strength=.6):
    return layer_guidance.refine(net, base.clone(), target, base.new_ones(len(base)), steps=steps, strength=strength)
