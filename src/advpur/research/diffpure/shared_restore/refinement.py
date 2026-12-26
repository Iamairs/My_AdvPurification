"""Post-estimation controls for one denoiser. This module never queries a classifier at inference."""
import torch
from torch import nn

from . import bias, guided


def correct(x, z, *, gain=1., detail=1., protect=0., size=5):
    """Adjust coarse and fine conditional-mean shrinkage inside the same displacement budget."""
    if gain == detail == 1.:
        return z
    return bias.expand(x, z, gain=gain, dc=gain, detail=detail, protect=protect, size=size)


class IntegratedRestore(nn.Module):
    """Compare a single full-network update with feedback from a preserved high-time observation.

    Additional low-time updates stay in the original input's box. Later steps
    may use a fresh semantic estimate or hold the high-time pair fixed.
    """

    def __init__(self, denoiser, *, gain=1., detail=1., protect=0., size=5, steps=1,
                 source="early", paired=True, refresh=False):
        super().__init__()
        self.denoiser = denoiser
        self.options = dict(gain=gain, detail=detail, protect=protect, size=size)
        self.steps, self.source, self.paired, self.refresh = steps, source, paired, refresh
        if steps < 1 or source not in ("early", "self", "none"):
            raise ValueError("Invalid integrated restoration schedule")

    def observation(self, image, noise):
        v = self.denoiser.observe(image, noise)
        if self.paired:
            v = .5*(v+self.denoiser.observe(image, -noise))
        return v

    def forward(self, x, noise=None):
        hint, z = None, x
        noisy = self.denoiser.feedback and self.source == "early"
        if noisy:
            noise = torch.randn_like(x) if noise is None else noise
        for step in range(self.steps):
            if noisy and (step == 0 or self.refresh):
                hint = self.observation(z, noise)
            out = self.denoiser.estimate(z, hint, source=self.source)[0]
            z = correct(z, out, **self.options)
            if step:
                z = guided.box(x, z)
        return z
