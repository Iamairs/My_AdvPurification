"""A single-observation deployment shared by variance, timing and gate comparisons."""

import torch
from torch import nn

from .adaptive import innovations, sample
from .policies import times
from .texture import TextureAdjustment
from .vp_policy import fields


def diffusion_parameters(mode, spec):
    if mode == "default":
        return spec["eta"], spec.get("variance", "small")
    if mode == "ddim":
        return 0.0, "small"
    return 1.0, mode


def restore(prior, x, g, field, spec, draws, mode, bf16):
    eta, variance = diffusion_parameters(mode, spec)
    grid = spec["grid"]
    t = times(g, field, spec["high"], grid[0])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        z = sample(prior, x, t, grid, draws, eta, variance=variance)
    return z, t


class GridPurifier(nn.Module):
    """Observation, frozen components and an exposed noise path, no target labels."""

    def __init__(
        self,
        prior,
        texture,
        spec,
        rule,
        *,
        classifier=None,
        spatial=None,
        cue=None,
        second=None,
        gain=None,
        protection=None,
        bf16=False,
    ):
        super().__init__()
        self.prior = prior
        self.texture = texture
        self.classifier = classifier
        self.spatial = spatial
        self.cue = cue
        self.second = second
        self.gain = gain
        self.protection = protection
        self.bf16 = bf16
        self.spec = dict(spec)
        self.gate, self.layout, self.mode = rule
        if self.gate not in ("base", "fixed") and (
            cue is None or cue.name != self.gate
        ):
            raise ValueError("Wrong or absent whole-image calibration")
        if self.gate == "two" and second is None:
            raise ValueError("Missing second classifier")
        if classifier is None and (
            self.layout not in ("uniform", "zone")
            or self.gate not in ("base", "fixed", "texture")
        ):
            raise ValueError("Missing saliency or consistency classifier")
        if spatial is None and (
            self.layout in ("zone", "joint", "guard") or protection
        ):
            raise ValueError("Missing structural evidence")

    def forward(self, x, draws=None, return_maps=False):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected single-channel MSTAR chips")
        if draws is None:
            draws = innovations(x, self.spec["grid"])
        if self.gate == "fixed":
            g = x.new_ones((len(x), 1, 1, 1))
        elif self.gate == "base":
            g = self.texture(x)[0].sigmoid()
        else:
            g = self.cue(x, self.texture, self.classifier, self.second)
        maps = self.spatial(x) if self.spatial is not None else {}
        w = fields(x, self.classifier, maps, [self.layout])[self.layout]
        z, t = restore(self.prior, x, g, w, self.spec, draws, self.mode, self.bf16)
        if self.gain or self.protection:
            z = TextureAdjustment(x, z, maps).apply(
                rule=self.gain or {}, protect=self.protection
            )
        return (z, {**maps, "gate": g, "T": t, "allocation": w}) if return_maps else z
