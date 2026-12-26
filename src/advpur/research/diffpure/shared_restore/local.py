"""Bounded full-frame readout. A single shared diffusion model supplies all its observations."""
import torch
from torch import nn
from torch.nn import functional as F

from . import cues


class SpatialReadout(nn.Module):
    """Match parameter counts across controls, including when some features are masked."""

    def __init__(self, mode="all", width=24, radius=8.):
        super().__init__()
        if mode not in cues.MODES or width < 1 or radius <= 0:
            raise ValueError("Invalid spatial readout")
        self.mode = mode
        self.radius = radius/255
        self.stem = nn.Conv2d(len(cues.FIELDS), width, 3, padding=1)
        self.body = nn.Sequential(*[
            nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=k, dilation=k))
            for k in (1, 2, 4, 2)
        ])
        self.out = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(width, 1, 1))

    def forward(self, x, fields):
        if fields.shape[:2] != (len(x), len(cues.FIELDS)) or fields.shape[-2:] != x.shape[-2:] or x.size(1) != 1:
            raise ValueError("Need aligned gray image and diffusion observations")
        h = self.stem(cues.masked(fields, self.mode))
        delta = self.radius*torch.tanh(self.out(h+self.body(h)))
        return (x+delta).clamp(0, 1)


def paired_error(image, clean, multiscale=True):
    """Same-instance error, in units of the 8/255 correction radius. No classifier loss."""
    if image.shape != clean.shape:
        raise ValueError("Mismatched targets")
    error = (image-clean)*(255/8)
    loss = error.square().mean()
    if multiscale:
        def avg(k):
            return F.avg_pool2d(error, k, stride=2, padding=k//2, count_include_pad=False)
        loss = loss+avg(9).square().mean()+.75*(avg(5)-avg(17)).square().mean()
    return loss


class LocalRestore(nn.Module):
    """Use one EMA and one spatial head. Keep input derivatives through the observations."""

    def __init__(self, shared, head):
        super().__init__()
        self.shared = shared
        self.head = head

    def forward(self, x, noise=None):
        observations = cues.fields(self.shared, x, noise, mode=self.head.mode)
        return self.head(x, observations)
