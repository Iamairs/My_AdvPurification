"""Reproducible single-view spatial release under stochastic reverse VP sampling."""

import torch
from torch import nn

from .policies import priorities, times
from .reverse_vp import draws, reverse
from .routing import allocate, attention, relative, resize
from .zones import zone_maps


def fields(x, clf, spatial, layouts):
    """Compute only the terms requested by a given VP comparison."""
    results = {}
    if "uniform" in layouts or "fixed" in layouts:
        results["uniform"] = torch.zeros_like(x)
    if "center" in layouts:
        results["center"] = priorities(x, clf)["center"]
    if {"attention", "shift", "joint", "guard"}.intersection(layouts):
        h = attention(clf, x)
        results["attention"] = allocate(h, x.shape[-2:])
        results["shift"] = results["attention"].roll(
            tuple(k // 2 for k in x.shape[-2:]), (-2, -1)
        )
        if {"guard", "joint"}.intersection(layouts):
            a = relative(spatial["support"])
            joint = h * (0.5 + a)
            results["joint"] = allocate(joint, x.shape[-2:])
            mask = 1 - 0.65 * spatial["scatter"] * (1 - resize(a, x.shape[-2:]))
            results["guard"] = allocate(
                resize(joint, x.shape[-2:]) * mask, x.shape[-2:]
            )
    if {"zone", "zone_shift"}.intersection(layouts):
        candidates, _ = zone_maps(x, spatial)
        for name in ("zone", "zone_shift"):
            results[name] = candidates[name]
    return {k: results["uniform" if k == "fixed" else k] for k in layouts}


def release(spec, g, field, layout):
    if layout == "fixed":
        g = torch.ones_like(g)
    t = times(
        g,
        field,
        spec["high"],
        spec["mesh"][0],
        delta=spec["delta"],
        floor=spec["floor"],
    )
    return t, g


class SpatialVP(nn.Module):
    """For deployment, only the activated components are required. No paired image."""

    def __init__(
        self,
        prior,
        gate,
        spec,
        layout="uniform",
        *,
        classifier=None,
        evidence=None,
        bf16=False,
    ):
        super().__init__()
        self.prior = prior
        self.gate = gate
        self.classifier = classifier
        self.evidence = evidence
        self.spec = dict(spec)
        self.bf16 = bf16
        self.layout = layout
        if layout not in {
            "uniform",
            "fixed",
            "attention",
            "shift",
            "zone",
            "zone_shift",
            "center",
            "joint",
            "guard",
        }:
            raise ValueError("Unknown spatial VP layout")
        if classifier is None and layout in {
            "attention",
            "shift",
            "center",
            "joint",
            "guard",
        }:
            raise ValueError("Missing saliency classifier")
        if evidence is None and layout in {"zone", "zone_shift", "joint", "guard"}:
            raise ValueError("Missing spatial evidence")
        if self.spec["mesh"][0] < spec["high"] + spec["delta"]:
            raise ValueError("Release exceeds time grid")

    def forward(self, x, randomness=None, return_maps=False):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected MSTAR chips")
        if randomness is None:
            randomness = draws(x, self.spec["mesh"][0])
        g = self.gate(x)[0].sigmoid()
        spatial = self.evidence(x) if self.evidence is not None else {}
        field = fields(x, self.classifier, spatial, [self.layout])[self.layout]
        t, g = release(self.spec, g, field, self.layout)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            z = reverse(self.prior, x, self.spec["mesh"], randomness, times=t)
        if return_maps:
            return z, {**spatial, "gate": g, "T": t, "allocation": field}
        return z
