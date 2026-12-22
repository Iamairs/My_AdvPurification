"""Distinguish scattering structure from spatial contamination in a single chip."""

import torch
from torch import nn
from torch.nn import functional as F

from . import EPS


def average(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def average_contrast(x):
    """Bright features whose 5x5 contrast exceeds the nominal L-infinity allowance."""
    contrast = (x - average(x, 5)) * (25 / 24)
    excess = (contrast - 2 * EPS).clamp_min(0)
    return (excess / (excess + 0.10)) * ((x - 0.60) * 12).sigmoid()


class ScatterMap(nn.Module):
    """Soft RELAX heatmap predictor. No complex data, classifier or position at inference."""

    def __init__(self):
        super().__init__()
        layers = [nn.PixelUnshuffle(2), nn.Conv2d(12, 32, 3, padding=1), nn.SiLU()]
        for d in [1, 2, 3, 2, 1]:
            layers.extend([nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.SiLU()])
        layers.extend([nn.Conv2d(32, 4, 1), nn.PixelShuffle(2)])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        mean = average(x, 7)
        contrast = x - mean
        surrounding = F.avg_pool2d(x, 4)
        surrounding = F.interpolate(
            average(surrounding, 7), x.shape[-2:], mode="bilinear", align_corners=False
        )
        feat = torch.cat(((x - 0.35) * 6, contrast * 8, (mean - surrounding) * 10), 1)
        return self.layers(feat)


class ContaminationMap(nn.Module):
    """Per-cell support and amplitude estimates learned from training observations."""

    def __init__(self):
        super().__init__()
        layers = [nn.PixelUnshuffle(2), nn.Conv2d(8, 32, 3, padding=1), nn.SiLU()]
        for stride in [1, 1, 2, 1, 2]:
            layers.extend([nn.Conv2d(32, 32, 3, padding=1, stride=stride), nn.SiLU()])
        layers.extend([nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 2, 1)])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        high = x - average(x, 7)
        rms = (average(high.square(), 9) + 1e-4).sqrt()
        global_rms = (high.square().mean((-2, -1), keepdim=True) + 1e-4).sqrt()
        return self.layers(torch.cat((high / rms, high / global_rms), 1))


class SpatialEvidence(nn.Module):
    """Two independently trained models with no access to reference images."""

    def __init__(self):
        super().__init__()
        self.scatter = ScatterMap()
        self.contamination = ContaminationMap()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected MSTAR [B,1,128,128] observations")
        s = self.scatter(x).sigmoid()
        support, amplitude = self.contamination(x).sigmoid().chunk(2, 1)
        return {"scatter": s, "support": support, "amplitude": amplitude}
