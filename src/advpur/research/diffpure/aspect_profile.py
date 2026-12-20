"""Restore aggregate target contrast without copying observed pixel details."""

import torch
import torch.nn.functional as F

from .bias import box


def profile_update(observed, estimate, *, gain=0.5, cap=4 / 255, shifted=False):
    reference = box(observed, 5) - box(observed, 17)
    current = box(estimate, 5) - box(estimate, 17)
    if shifted:
        reference = reference.roll(32, dims=-1)
    grow = torch.zeros_like(current)
    for sign in (1, -1):
        observed_map = F.avg_pool2d((reference * sign).clamp_min(0), 8)
        estimated_map = F.avg_pool2d((current * sign).clamp_min(0), 8)
        difference = F.interpolate(
            observed_map - estimated_map,
            size=estimate.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        allowed = (current * (sign * 32)).clamp(0, 1)
        grow = grow + sign * difference * allowed
    # Decouple the addition from the smooth offset estimated by the bias network.
    return (gain * (grow - box(grow, 17))).clamp(-cap, cap)


def match_energy(control, target):
    numerator = target.flatten(1).norm(dim=1)
    denominator = control.flatten(1).norm(dim=1).clamp_min(1e-12)
    return control * (numerator / denominator)[:, None, None, None]


def restore_contrast(observed, estimate, baseline_update, mode):
    if mode == "profile":
        update = baseline_update
    elif mode == "shifted":
        alt = profile_update(observed, estimate, shifted=True)
        update = match_energy(alt, baseline_update)
    elif mode == "detail":
        difference = estimate - observed
        alt = box(difference, 17) - box(difference, 5)
        update = match_energy(alt, baseline_update)
    else:
        raise ValueError(f"Unknown contrast mode {mode}")
    return (estimate + update).clamp(0, 1)
