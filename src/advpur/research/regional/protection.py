"""Recover sparse, supported structure after a common purification operation."""

import torch
from torch import nn
from torch.nn import functional as F

from . import EPS
from .routing import resize
from .spatial import average

MODES = (
    "pixel",
    "detail",
    "interval",
    "high_interval",
    "variance",
    "joint_pixel",
    "joint_detail",
)
LOCATIONS = ("scatter", "shift", "mean", "rms", "intensity", "bright")


def smooth_brightness(x):
    axis = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(axis[:, None].square() + axis.square()) / 4.5)
    field = F.conv2d((x - 0.7).clamp_min(0).pow(4), kernel[None, None], padding=5)
    return field / field.amax((-2, -1), keepdim=True).clamp_min(1e-8)


def excess(difference, margin):
    return difference - difference.clamp(-margin, margin)


def expand_support(s, power):
    if power < 1:
        raise ValueError("Expected support power of at least 1")
    return 1 - (1 - s).pow(power)


class Corrections:
    """Share observation-only feature maps across counterfactual readouts."""

    def __init__(self, x, restored, evidence):
        if x.shape != restored.shape or x.shape != evidence["scatter"].shape:
            raise ValueError("Mismatched observations, output and heatmap")
        self.x = x
        self.restored = restored
        self.evidence = evidence
        self.scatter = evidence["scatter"]
        self.suspicion = resize(evidence["support"], x.shape[-2:])
        self.maps = {"scatter": self.scatter}
        self.changes = {}

    def correction(self, mode, a_mode="local"):
        if mode not in MODES or a_mode not in (
            "local",
            "mean",
            "shift",
            "none",
            "full",
        ):
            raise ValueError("Unknown restoration rule")
        key = mode, a_mode
        if key in self.changes:
            return self.changes[key]
        d = self.x - self.restored
        if mode in ("high_interval", "detail", "joint_detail"):
            d = (d - average(d, 5)) * (25 / 24)
            margin = 2 * EPS
        else:
            margin = EPS
        if mode in ("interval", "high_interval"):
            d = excess(d, margin)
        elif mode == "variance":
            u = self.x - average(self.x, 5)
            v = self.restored - average(self.restored, 5)
            scale = (
                (average(u.square(), 9) + 1e-4) / (average(v.square(), 9) + 1e-4)
            ).sqrt()
            d = v * (scale.clamp(0.6, 1.6) - 1)
        elif mode.startswith("joint"):
            a = self.suspicion
            if a_mode == "mean":
                a = a.mean((-2, -1), keepdim=True)
            elif a_mode == "shift":
                a = a.roll((64, 64), (-2, -1))
            elif a_mode == "none":
                a = torch.zeros_like(a)
            elif a_mode == "full":
                a = torch.ones_like(a)
            d = torch.lerp(d, excess(d, margin), a)
        self.changes[key] = d
        return d

    def apply(self, mode, power, strength, location="scatter", a_mode="local"):
        """Return the image and the effective protection weight, before clipping."""
        if location not in LOCATIONS or not 0 <= strength <= 1:
            raise ValueError("Invalid protection rule")
        if location == "bright" and location not in self.maps:
            self.maps[location] = smooth_brightness(self.x)
        if location == "intensity" and location not in self.maps:
            self.maps[location] = self.x.pow(4)
        source = self.maps.get(location, self.scatter)
        alpha = expand_support(source, power) * strength
        change = self.correction(mode, a_mode)
        if location == "shift":
            alpha = alpha.roll((64, 64), (-2, -1))
        elif location == "mean":
            alpha = alpha.mean((-2, -1), keepdim=True).expand_as(source)
        elif location == "rms":
            # Match pre-clamp correction energy per chip, including the chosen A rule.
            energy = (change * alpha).square().mean((-2, -1), keepdim=True)
            total = change.square().mean((-2, -1), keepdim=True)
            alpha = (
                (energy / total.clamp_min(1e-16))
                .clamp_min(1e-20)
                .sqrt()
                .expand_as(source)
            )
        return (self.restored + change * alpha).clamp(0, 1), alpha


class ProtectedPurifier(nn.Module):
    """Couple a differentiable base purifier and observation-only structure restoration."""

    def __init__(self, base, evidence, rule):
        super().__init__()
        self.base = base
        self.evidence = evidence
        self.rule = dict(rule)

    def forward(self, x, draws=None, return_maps=False):
        z, maps = self.base(x, draws, return_maps=True)
        spatial = self.evidence(x)
        restored, weight = Corrections(x, z, spatial).apply(**self.rule)
        if return_maps:
            return restored, {**maps, **spatial, "base": z, "protection": weight}
        return restored
