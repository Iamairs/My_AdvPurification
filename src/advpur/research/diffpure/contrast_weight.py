"""Reduce post-purification edits near strong local SAR intensity contrasts."""

import torch

from .bias import box


def contrast_confidence(observed, epsilon=8 / 255):
    """Smooth confidence in the sign of two concentric local means' difference."""
    contrast = box(observed, 5) - box(observed, 17)
    bound = 2 * epsilon
    confidence = ((contrast.abs() - bound) / bound).clamp(0, 1)
    return box(confidence, 9)


def edit_variants(field, confidence):
    """Keep the 2x correction and the preregistered contrast controls."""
    masked = field * (1 - 0.75 * confidence)
    original_rms = field.flatten(1).norm(dim=1)
    masked_rms = masked.flatten(1).norm(dim=1)
    gain = masked_rms / original_rms.clamp_min(1e-12)
    shifted = field * (1 - 0.75 * confidence.roll(32, dims=-1))
    shifted_rms = shifted.flatten(1).norm(dim=1)
    return {
        "uniform": field,
        "contrast_mask": masked,
        "equal_rms": field * gain[:, None, None, None],
        "shifted_mask": shifted
        * (masked_rms / shifted_rms.clamp_min(1e-12))[:, None, None, None],
    }
