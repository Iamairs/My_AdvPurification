"""Class-free coarse bias estimation for MSTAR diffusion experiments."""

import torch
from torch import nn
import torch.nn.functional as F


def box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


class Bias(nn.Module):
    def __init__(self, details=True):
        super().__init__()
        self.details = details
        self.net = nn.Sequential(
            nn.Conv2d(4 if details else 1, 24, 3, padding=1),
            nn.SiLU(),
            *[
                op
                for dilation in (1, 2, 4, 2, 1)
                for op in (
                    nn.Conv2d(24, 24, 3, padding=dilation, dilation=dilation),
                    nn.SiLU(),
                )
            ],
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        # 4x4 patch brightness, dispersion, and two directional differences.
        pool = lambda t: F.avg_pool2d(t, 4)
        m = pool(x)
        feats = [(m - 0.33) * 10]
        if self.details:
            std = (pool(x.square()) - m.square()).clamp_min(1e-8).sqrt()
            feats.append((std - 0.1) * 20)
            for axis in (-1, -2):
                dif = x.diff(dim=axis).abs()
                feats.append(
                    (
                        pool(
                            F.pad(
                                dif,
                                (0, 1, 0, 0) if axis == -1 else (0, 0, 0, 1),
                                mode="replicate",
                            )
                        )
                        - 0.08
                    )
                    * 25
                )
        coarse = self.net(torch.cat(feats, dim=1))
        return F.interpolate(
            coarse.tanh(), scale_factor=4, mode="bilinear", align_corners=False
        ) * (8 / 255)


def synthetic(x, step):
    # Synthetic spatially correlated bias. No attack, classifier or labels.
    n = len(x)
    grid = (4, 8, 16)[step % 3]
    field = F.interpolate(
        torch.randn(n, 1, grid, grid, device=x.device),
        size=128,
        mode="bilinear",
        align_corners=False,
    )
    z = field + torch.randn_like(x) * torch.rand(n, 1, 1, 1, device=x.device) * 2
    mag = (torch.rand(n, 1, 1, 1, device=x.device) * 6 + 4) / 255
    mag[::5] = 0
    return (x + mag * (3 * z).tanh()).clamp(0, 1)


class BiasCorrectedPurifier(nn.Module):
    """Correct only the smooth residual field. Keep both paths differentiable."""

    def __init__(self, purifier, estimator, gain=2.0):
        super().__init__()
        self.purifier = purifier
        self.estimator = estimator
        self.gain = float(gain)

    def forward(self, x, **kwargs):
        z = self.purifier(x, **kwargs)
        return (z - self.gain * self.estimator(x)).clamp(0, 1)
