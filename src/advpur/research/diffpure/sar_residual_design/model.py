"""One paired DDIM, two candidates, and overlapping 8x8 local decisions."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..paired_displacement import drift, mechanism
from ..paired_displacement.model import trace

WINDOW, STRIDE = 8, 4
MODES = ("dual", "tied", "pixel", "texture", "global")
PAIRS = ("standard", "raw", "weak", "filter")


class Candidates(NamedTuple):
    light: torch.Tensor
    strong: torch.Tensor
    features: torch.Tensor


class Paths(NamedTuple):
    dp: torch.Tensor
    dn: torch.Tensor
    first: torch.Tensor
    plain: torch.Tensor


def paths(purifier, image, noise):
    """Call the U-Net once at +z, once at -z, and 20 times from the original input."""
    if image.ndim != 4 or image.size(1) != 1 or image.shape != noise.shape:
        raise ValueError("Expected N1HW input and same-shaped random field")
    mechanism.schedule(purifier)
    dp = drift.probe(purifier, image, noise) - image
    dn = drift.probe(purifier, image, -noise) - image
    first, plain = trace(purifier, image, noise)
    return Paths(dp, dn, first, plain)


def windows(image):
    if (image.ndim != 4 or image.size(1) != 1 or
            any(n < WINDOW or (n - WINDOW) % STRIDE for n in image.shape[-2:])):
        raise ValueError("Expected N1HW, dimensions fully covered by 8x8, stride 4")
    n, _, h, w = image.shape
    return F.unfold(image, WINDOW, stride=STRIDE).reshape(n, WINDOW**2, h // 4 - 1, w // 4 - 1)


def assemble(blocks):
    h, w = [(size + 1) * STRIDE for size in blocks.shape[-2:]]
    summed = F.fold(blocks.flatten(2), (h, w), WINDOW, stride=STRIDE)
    # Each 4x4 cell on an edge receives half as many contributions along that axis.
    y = torch.arange(h, device=blocks.device)
    x = torch.arange(w, device=blocks.device)
    cy = 1 + ((y >= STRIDE) & (y < h - STRIDE)).long()
    cx = 1 + ((x >= STRIDE) & (x < w - STRIDE)).long()
    return (summed / (cy[:, None] * cx[None, :])).clamp(0, 1)


def rms(blocks):
    # vector_norm defines a finite zero subgradient at a black window.
    return torch.linalg.vector_norm(blocks, dim=1, keepdim=True) / WINDOW


def decompose(b, s):
    rb, rs = rms(b), rms(s)
    ub, us = b / rb.clamp_min(1e-12), s / rs.clamp_min(1e-12)
    return rb, rs, torch.where(rb == 0, us, ub), torch.where(rs == 0, ub, us)


def describe(light, strong, even, odd):
    b, s = windows(light), windows(strong)
    rb, rs, ub, us = decompose(b, s)
    cosine = (ub * us).mean(1, keepdim=True).clamp(0, 1)
    features = torch.cat([rb, rs, cosine, rms(windows(even)), rms(windows(odd)), rms(s - b)], 1)
    return Candidates(light, strong, features)


def from_paths(image, v, pair="standard"):
    if pair not in ("standard", "raw", "weak"):
        raise ValueError("Unknown diffusion pair")
    even, odd = (v.dp + v.dn) * 0.5, (v.dp - v.dn) * 0.5
    light = (image + 2 * even).clamp(0, 1)
    if pair == "weak":
        return describe(image, light, even, odd)
    strong = (v.plain + v.dp).clamp(0, 1)
    return describe(image if pair == "raw" else light, strong, even, odd)


def filtered(image):
    def blur(sigma, radius):
        x = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        w = torch.softmax(-0.5 * (x / sigma).square(), 0)
        return F.conv2d(F.pad(image, (radius,) * 4, mode="replicate"), torch.outer(w, w)[None, None])

    light, strong = blur(0.6, 2), blur(1.5, 5)
    return describe(light, strong, light - image, torch.zeros_like(image))


def generate(purifier, image, noise, pair="standard"):
    if pair == "filter":
        return filtered(image)
    if pair == "weak":
        # No DDIM trajectory for the no-strong ablation.
        dp = drift.probe(purifier, image, noise) - image
        dn = drift.probe(purifier, image, -noise) - image
        return from_paths(image, Paths(dp, dn, image, image), pair)
    return from_paths(image, paths(purifier, image, noise), pair)


def mix_blocks(b, s, amplitude, layout, mode="dual"):
    """Work before overlap and clipping. Gate maps broadcast over the 64 entries."""
    if mode not in MODES:
        raise ValueError(f"Unknown fusion mode {mode}")
    if mode in ("pixel", "tied"):
        layout = amplitude
    if mode == "pixel":
        q = torch.lerp(b, s, amplitude)
    elif mode == "texture":
        mb, ms = b.mean(1, keepdim=True), s.mean(1, keepdim=True)
        q = torch.lerp(mb, ms, amplitude) + torch.lerp(b - mb, s - ms, layout)
    else:
        rb, rs, ub, us = decompose(b, s)
        v = torch.lerp(ub, us, layout)
        q = torch.lerp(rb, rs, amplitude) * v / rms(v).clamp_min(1e-12)
    # Preserve exact endpoints even with finite-precision normalization.
    q = torch.where((amplitude == 0) & (layout == 0), b, q)
    return torch.where((amplitude == 1) & (layout == 1), s, q)


def fuse(pair, gates, mode="dual"):
    if gates.ndim != 4 or gates.size(1) != 2 or gates.size(0) != pair.light.size(0):
        raise ValueError("Need two NCHW weight maps for each image")
    a, u = gates.chunk(2, 1)
    return assemble(mix_blocks(windows(pair.light), windows(pair.strong), a, u, mode))


class LocalMixer(nn.Module):
    """Statistics belong to a specific training candidate pair, stored with the weights."""

    def __init__(self, mean, scale, mode="dual"):
        super().__init__()
        if mode not in MODES or mean.numel() != 6 or scale.numel() != 6:
            raise ValueError("Invalid mixer settings")
        self.mode = mode
        self.register_buffer("mean", mean.reshape(1, 6, 1, 1))
        self.register_buffer("scale", scale.reshape(1, 6, 1, 1).clamp_min(1e-6))
        self.head = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 2, 1),
        )

    def weights(self, features):
        logits = self.head((features - self.mean) / self.scale)
        if self.mode in ("pixel", "tied"):
            logits = logits.mean(1, keepdim=True).expand(-1, 2, -1, -1)
        if self.mode == "global":
            logits = logits.mean((2, 3), keepdim=True)
        return logits.sigmoid()

    def forward(self, pair):
        return fuse(pair, self.weights(pair.features), self.mode)


class ResidualPurifier(nn.Module):
    """Image-only deployment. The classifier and clean references are absent."""

    def __init__(self, purifier, mixer, pair="standard"):
        super().__init__()
        if pair not in PAIRS:
            raise ValueError(f"Unknown candidate pair {pair}")
        self.purifier = purifier.eval().requires_grad_(False) if purifier is not None else None
        self.mixer = mixer
        self.pair = pair

    def forward(self, image, noise=None):
        noise = torch.randn_like(image) if noise is None else noise
        return self.mixer(generate(self.purifier, image, noise, self.pair))
