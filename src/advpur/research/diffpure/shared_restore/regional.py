"""Adapt how much regenerated texture to return according to local amplitude support."""
import torch

from . import fusion


def support(image, *, threshold=1.6, window=11):
    """Continuous local energy and surrounding support; no position or clean input."""
    if image.ndim != 4 or image.shape[1] != 1 or window % 2 != 1 or window >= min(image.shape[-2:]):
        raise ValueError("Invalid spatial support")
    energy = (fusion.local_mean(image.square(), 3)+1e-8).sqrt()
    centered = energy-energy.mean((2, 3), keepdim=True)
    amplitude = centered/(centered.square().mean((2, 3), keepdim=True)+1e-6).sqrt()
    core = ((amplitude-threshold)/.18).sigmoid()
    return 1-(-18*fusion.local_mean(core, window)).exp()


def combine(base, generated, mask, *, amount=1., component="full"):
    if not 0 <= amount <= 1 or base.shape != generated.shape or base.shape != mask.shape:
        raise ValueError("Unregistered images")
    residual = generated-base
    if component == "texture":
        residual = residual-fusion.local_mean(residual, 5)
    elif component == "smooth":
        residual = fusion.local_mean(residual, 5)
    elif component == "detail":
        residual = residual-fusion.local_mean(residual, 3)
    elif component != "full":
        raise ValueError("Unexpected band")
    return (base+amount*(1-mask)*residual).clamp(0, 1)


def modulation(base, support_weight, *, moved=False):
    """Estimate protection from amplitude only, with an optional shifted spatial control."""
    a = support(base)
    if moved:
        a = a.roll((38, -40), (-2, -1))
    return (a*support_weight).clamp(0, 1)
