"""Estimate a clean contrast profile using an observed image and its broad-bias correction."""

import torch
from torch import nn
import torch.nn.functional as F

from .profile_interval import profile


def reference_features(observed, preadjusted):
    measured = profile(observed)
    alternative = profile(preadjusted)
    features = torch.cat(
        (
            measured * 32,
            (alternative - measured) * 64,
            (F.avg_pool2d(observed, 8) - 0.33) * 10,
        ),
        1,
    )
    return measured, features


def view_precision(own, near, gray_scale=2 / 255):
    # Prefer strong profiles which repeat in another acquisition of the same vehicle.
    strength = (own + near) * 0.5
    reliability = gray_scale / (gray_scale + (own - near).abs())
    return 0.25 + 0.75 * (strength / (gray_scale + strength)) * reliability


class ProfileReference(nn.Module):
    """Learn a small edit in pooled contrast coordinates."""

    def __init__(self, cap=4 / 255, channels=5):
        super().__init__()
        self.cap = cap
        self.net = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(24, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, measured, features):
        return (measured + self.cap * self.net(features).tanh()).clamp_min(0)


def trajectory_features(observed, preadjusted, purified):
    native = profile(purified)
    seen = profile(observed)
    proxy = profile(preadjusted)
    features = torch.cat(
        (
            native * 32,
            (seen - native) * 32,
            (proxy - seen) * 64,
            (F.avg_pool2d(observed, 8) - 0.33) * 10,
        ),
        1,
    )
    return native, features
