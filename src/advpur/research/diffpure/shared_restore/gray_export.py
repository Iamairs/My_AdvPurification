"""Bounded eight-bit image delivery. Discrete export is outside the continuous defense."""


import torch


def bounded_uint8(observed, restored):
    """Nearest admissible gray level relative to the original floating input.

    A 0.00003-gray tolerance covers float32 round trips through [0,1]. The grid
    is in the image domain and is never part of gradient-based model inference.
    """
    if (observed.shape != restored.shape or observed.device != restored.device
            or not observed.is_floating_point() or not restored.is_floating_point()):
        raise ValueError("Expected matched floating-point image tensors")
    if (not torch.isfinite(observed).all() or not torch.isfinite(restored).all()
            or observed.min() < 0 or observed.max() > 1 or restored.min() < 0 or restored.max() > 1):
        raise ValueError("Expected finite [0,1] images")
    gray = observed.double()*255
    lower = (gray-8-3e-5).ceil().clamp_min(0)
    upper = (gray+8+3e-5).floor().clamp_max(255)
    rounded = (restored.float()*255).round()
    return torch.minimum(upper, torch.maximum(lower, rounded)).to(torch.uint8)
