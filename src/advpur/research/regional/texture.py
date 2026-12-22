"""Observation-guided modulation of the texture of a restored image."""

import torch

from .protection import Corrections
from .routing import resize
from .spatial import average


def pool(image, width):
    if not width:
        return image.mean((-2, -1), keepdim=True)
    if width < 1 or width % 2 != 1:
        raise ValueError("Expected an odd window width")
    if width < 13:
        return average(image, width)
    # Separable averages to reduce work for wide box filters.
    h = width // 2
    import torch.nn.functional as F

    horizontal = F.avg_pool2d(
        image, (1, width), stride=1, padding=(0, h), count_include_pad=False
    )
    return F.avg_pool2d(
        horizontal, (width, 1), stride=1, padding=(h, 0), count_include_pad=False
    )


class TextureAdjustment:
    def __init__(self, x, z, spatial=None):
        if x.shape != z.shape:
            raise ValueError("Image shapes differ")
        self.x = x
        self.z = z
        self.spatial = spatial
        self.cache = {}

    def component(self, highpass):
        if highpass not in self.cache:
            self.cache[highpass] = (
                self.x - pool(self.x, highpass),
                self.z - pool(self.z, highpass),
            )
        return self.cache[highpass]

    def displacement(self, mode="anchor", highpass=0, strength=1, width=0):
        if mode == "anchor":
            return torch.zeros_like(self.z)
        u, v = self.component(highpass)
        if mode == "scale":
            return (strength - 1) * v
        if mode != "match":
            raise ValueError("Unknown adjustment")
        key = highpass, width
        if key not in self.cache:
            ratio = (
                (pool(u.square(), width) + 1e-4) / (pool(v.square(), width) + 1e-4)
            ).sqrt()
            self.cache[key] = (ratio.clamp(0.6, 1.6) - 1) * v
        return strength * self.cache[key]

    def apply(self, *, rule, layout="uniform", protect=None):
        d = self.displacement(**rule)
        if layout != "uniform":
            if self.spatial is None:
                raise ValueError("Spatial evidence is required")
            s = self.spatial["scatter"]
            a = resize(self.spatial["support"], self.x.shape[-2:])
            fields = {
                "protect": 1 - s,
                "emphasize": 1 + s,
                "joint": (1 - s) * (0.5 + a),
                "local": 0.5 + a,
                "shift": (1 - s).roll((64, 64), (-2, -1)),
            }
            if layout not in fields:
                raise ValueError("Unknown location")
            weight = fields[layout]
            rms = d.square().mean((-2, -1), keepdim=True)
            denom = (weight * d).square().mean((-2, -1), keepdim=True)
            d = (weight * d) * ((rms + 1e-12) / (denom + 1e-12)).sqrt()
        out = (self.z + d).clamp(0, 1)
        if protect:
            if self.spatial is None:
                raise ValueError("Missing protection inputs")
            out, _ = Corrections(self.x, out, self.spatial).apply(**protect)
        return out
