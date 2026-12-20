"""Uncertainty intervals for pooled bright and dark contrast."""

import torch
import torch.nn.functional as F
from .bias import box


def contrast(x):
    return box(x, 5) - box(x, 17)


def profile(x):
    c = contrast(x)
    return F.avg_pool2d(torch.cat((c, -c), 1).relu(), 8)


def bounded_profile(observed, epsilon):
    """Bounds valid for any clean input within epsilon in pixel L-infinity."""
    b, ch, h, w = observed.shape
    if ch != 1 or h % 8 or w % 8:
        raise ValueError(
            "Expected single-channel images with dimensions divisible by eight"
        )
    c = contrast(observed)
    signed = torch.cat((c, -c), 1)
    ones = torch.ones_like(c[:1])
    count5 = 25 * F.avg_pool2d(ones, 5, 1, 2)
    count17 = 289 * F.avg_pool2d(ones, 17, 1, 8)
    # The receptive field of the smaller average is contained in the larger.
    rho = 2 * epsilon * (1 - count5 / count17)
    active = (signed > 0).to(c).reshape(b * 2, 1, h, w) / 64

    def tile_adj(count, size):
        samples = F.unfold(active / count, (8, 8), stride=8)
        tiles = samples.transpose(1, 2).reshape(-1, 1, 8, 8)
        weights = tiles.new_ones(1, 1, size, size)
        return F.conv_transpose2d(tiles, weights)

    adjoint = F.pad(tile_adj(count5, 5), (6, 6, 6, 6)) - tile_adj(count17, 17)
    # Drop any kernel coefficients outside the actual image.
    valid = F.unfold(ones, (24, 24), padding=8, stride=8).transpose(1, 2)
    valid = valid.reshape(1, -1, 1, 24, 24)
    adjoint = adjoint.reshape(b * 2, -1, 1, 24, 24)
    linear_radius = epsilon * (adjoint.abs() * valid).sum((2, 3, 4)).reshape(
        b, 2, h // 8, w // 8
    )
    p = F.avg_pool2d(signed.relu(), 8)
    remainder = F.avg_pool2d((rho - signed.abs()).clamp_min(0), 8)
    lower = torch.maximum(
        (p - linear_radius).clamp_min(0), F.avg_pool2d((signed - rho).relu(), 8)
    )
    upper = torch.minimum(
        p + linear_radius + remainder, F.avg_pool2d((signed + rho).relu(), 8)
    )
    return lower, upper


BIN_EDGES = (1, 2, 4, 8, 16)


def empirical_profile(observed, calibration):
    pure = profile(observed)
    edges = pure.new_tensor(BIN_EDGES) / 255
    idx = torch.bucketize(pure.contiguous(), edges)
    values = pure.new_tensor(calibration["table"])
    features = torch.arange(2, device=pure.device).view(1, 2, 1, 1)
    diff = values[features, idx] / 255
    return (pure + diff[..., 0]).clamp_min(0), pure + diff[..., 1]


def profile_feedback(estimate, target, gain=0.5, cap=4 / 255):
    c = contrast(estimate)
    signed = torch.cat((c, -c), 1)
    current = F.avg_pool2d(signed.relu(), 8)
    mark = F.interpolate(
        target - current, size=estimate.shape[-2:], mode="bilinear", align_corners=False
    )
    contribution = mark * (32 * signed).clamp(0, 1)
    grow = contribution[:, 0:1] - contribution[:, 1:2]
    return (gain * (grow - box(grow, 17))).clamp(-cap, cap)
