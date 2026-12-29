"""DDIM states and noise-regression targets for the paired development study."""
from __future__ import annotations

import math

import torch

from .conditional import times


class Schedule:
    """The same clipping and epsilon reconstruction as DiffusionPurifier._reverse."""

    def __init__(self, process, level=20):
        if (process.model_mean_type.name != "EPSILON" or process.rescale_timesteps
                or list(process.timestep_map) != list(range(process.num_timesteps))
                or not 20 <= level <= process.num_timesteps):
            raise ValueError("Expected the pinned, unscaled epsilon schedule")
        self.grid = times(level)
        self.ab = tuple((math.sqrt(float(a)), math.sqrt(1-float(a))) for a in process.alphas_cumprod)
        self.inv = tuple((float(p), float(q)) for p, q in
                         zip(process.sqrt_recip_alphas_cumprod, process.sqrt_recipm1_alphas_cumprod, strict=True))
        self.sigma = self.ab[level-1][1]/self.ab[level-1][0]

    def start(self, image, noise):
        if image.shape != noise.shape or image.ndim != 4 or image.size(1) != 1:
            raise ValueError("A field is required per grayscale image")
        a, b = self.ab[self.grid[0]]
        return a*(image*2-1)+b*noise

    def advance(self, x, eps, k):
        t = self.grid[k]
        inv, ratio = self.inv[t]
        clean = (inv*x-ratio*eps).clamp(-1, 1)
        a, b = self.ab[t]
        ap, bp = self.ab[self.grid[k+1]] if k+1 < len(self.grid) else (1., 0.)
        return ap*clean+bp*((x-a*clean)/b), clean

    def run(self, fn, image, field, record=None):
        state = self.start(image, field)
        for k, i in enumerate(self.grid):
            time = torch.full((len(image),), i, device=image.device, dtype=torch.long)
            eps = fn(state, time, k)[:, :1]
            nxt, prediction = self.advance(state, eps, k)
            if record is not None:
                record(k, state, eps, prediction)
            state = nxt
        return ((state+1)*.5).clamp(0, 1)


def paired_targets(mode, clean, observed, a, b, sigma, teacher, *, gaussian=None, alternative=None):
    """Both teacher pairs are (state, epsilon before clipping) from the same raw chip."""
    z, eps = teacher
    if (mode not in ("B", "C", "D", "E") or z.shape != eps.shape or z.shape != clean.shape
            or clean.shape != observed.shape or clean.ndim != 4 or clean.size(1) != 1
            or a.shape != b.shape or a.shape != (len(clean), 1, 1, 1) or sigma <= 0):
        raise ValueError("Invalid pairing, scale or control")
    delta = (observed-clean)*(2/sigma)
    if mode == "D":
        if gaussian is None or gaussian.shape != clean.shape:
            raise ValueError("D needs the actual forward noise")
        z, eps = a*(2*clean-1)+b*gaussian, gaussian
    elif mode == "E":
        if alternative is None or any(v.shape != clean.shape for v in alternative):
            raise ValueError("E needs another clean trajectory")
        other, pred = alternative
        # The alternative x0 is (other - b * pred) / a. Express it at z + b * delta.
        eps = pred+(z-other)/b
    return z+b*delta, eps+delta
