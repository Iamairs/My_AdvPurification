"""SAR regional purification research. All inference maps use one observation only."""

import torch.nn.functional as F
from torch import nn

EPS = 8 / 255


def energy(delta):
    """RMS of four 4x4 signed means per 8x8 cell, relative to 8/255."""
    means = F.avg_pool2d(delta / EPS, 4)
    return (F.avg_pool2d(means.square(), 2) + 1e-12).sqrt()


class Restorer(nn.Module):
    """Predict a signed correction and a separate local anomaly score."""

    def __init__(self):
        super().__init__()
        layers = [nn.PixelUnshuffle(2), nn.Conv2d(4, 32, 3, padding=1), nn.SiLU()]
        for d in (1, 2, 4, 2, 1):
            layers.extend([nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.SiLU()])
        self.body = nn.Sequential(*layers)
        self.correction = nn.Conv2d(32, 4, 1)
        self.score = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        h = self.body((x - 0.35) * 8)
        delta = F.pixel_shuffle(self.correction(h), 2).tanh() * EPS
        a = self.score(F.avg_pool2d(h, 4)).sigmoid()
        return delta, a
