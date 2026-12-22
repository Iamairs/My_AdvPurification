"""Compare output-detail allocation under matched *visible* changes per image."""

import torch
from torch import nn

from .protection import smooth_brightness
from .routing import attention, resize
from .spatial import average

DIMS = (1, 2, 3)


def matched_detail(z, d, weight):
    """Scale a nonnegative reweighting of d to match ||clip(z+d)-z||.

    Once a pixel reaches a bound, its contribution stays fixed. Recompute the
    scale on free pixels. The arithmetic on each active set is differentiable.
    """
    if z.shape != d.shape or z.shape != weight.shape or z.ndim != 4:
        raise ValueError("Expected matching image-shaped tensors")
    total = ((z + d).clamp(0, 1) - z).square().sum(DIMS, keepdim=True)
    direction = d * weight
    sq = direction.square()
    limits = torch.where(direction > 0, 1 - z, z).square()
    fixed = torch.zeros_like(direction, dtype=torch.bool)
    for _ in range(6):
        spent = torch.where(fixed, limits, 0.0).sum(DIMS, keepdim=True)
        free = torch.where(fixed, 0.0, sq).sum(DIMS, keepdim=True)
        scale_sq = ((total - spent).clamp_min(0) / free.clamp_min(1.0e-20)).clamp_min(
            1.0e-20
        )
        fixed = fixed | (scale_sq * sq > limits)
    # Keep the saturated answer when rounding leaves no free pixels.
    return torch.where(
        fixed,
        torch.where(direction > 0, 1.0, 0.0),
        (z + scale_sq.sqrt() * direction).clamp(0, 1),
    )


FOCUSED = {
    "focus",
    "h",
    "h_local",
    "h_joint",
    "rotate_h",
    "rotate_h_focus",
    "bright_focus",
    "focus_matched",
    "joint_matched",
}


def equal_spread(first, second):
    """Use an equal relative spread before applying the shared scattering mask."""

    def standardized(value):
        mean = value.mean(DIMS, keepdim=True)
        dev = value.std(DIMS, correction=0, keepdim=True)
        return (value - mean) / dev.clamp_min(1e-7), dev / mean.clamp_min(1e-7)

    u, cv1 = standardized(first)
    v, cv2 = standardized(second)
    peak = torch.maximum(
        u.abs().amax(DIMS, keepdim=True), v.abs().amax(DIMS, keepdim=True)
    )
    limit = 0.95 / peak.clamp_min(1.0e-7)
    cv = torch.minimum(limit, torch.minimum(cv1, cv2))
    return 1 + cv * u, 1 + cv * v


def weights(x, maps, salience=None):
    s = maps["scatter"]
    a = resize(maps["support"], x.shape[-2:])
    protect = 1 - s
    amplify = 0.5 + a
    shift = (x.shape[-2] // 2, x.shape[-1] // 2)
    axes = (-2, -1)
    result = {
        "scatter": protect,
        "local": amplify,
        "joint": protect * amplify,
        "rotate_a": protect * amplify.flip(axes),
        "shift_a": protect * amplify.roll(shift, axes),
        "mean_a": protect * amplify.mean(axes, keepdim=True),
        "reverse_a": protect * (1.5 - a),
        "rotate_s": protect.flip(axes) * amplify,
        "rotate_joint": (protect * amplify).flip(axes),
        "bright": (1 - smooth_brightness(x)) * amplify,
    }
    axis = torch.linspace(-1, 1, 16, device=x.device, dtype=x.dtype)
    center = torch.exp(-4 * (axis[None, :].square() + axis[:, None].square()))[
        None, None
    ]
    result["center_focus"] = protect * (0.5 + resize(center, x.shape[-2:]))
    if salience is not None:
        h = 0.5 + resize(salience, x.shape[-2:])
        mh, ma = equal_spread(h, amplify)
        result.update(
            h=h,
            focus=protect * h,
            h_local=h * amplify,
            h_joint=h * protect * amplify,
            rotate_h=h.flip(axes),
            rotate_h_focus=protect * h.flip(axes),
            bright_focus=(1 - smooth_brightness(x)) * h,
            focus_matched=protect * mh,
            joint_matched=protect * ma,
        )
    return result


def enhance(z, weight, gain=0.12):
    d = gain * (z - average(z, 5))
    if weight is None:
        return (z + d).clamp(0, 1)
    return matched_detail(z, d, weight)


class DetailPurifier(nn.Module):
    """Attach the single-image detail correction to a differentiable purifier."""

    def __init__(self, base, evidence, layout="joint", classifier=None, gain=0.12):
        super().__init__()
        self.base = base
        self.evidence = evidence
        self.classifier = classifier
        self.layout = layout
        self.gain = gain
        if layout in FOCUSED and classifier is None:
            raise ValueError("Attention reference requires a classifier")

    def forward(self, x, *args, **kwargs):
        z = self.base(x, *args, **kwargs)
        if self.layout == "anchor":
            return z
        if self.layout == "uniform":
            return enhance(z, None, self.gain)
        salience = attention(self.classifier, x) if self.layout in FOCUSED else None
        if self.layout in ("h", "rotate_h"):
            field = 0.5 + resize(salience, x.shape[-2:])
            if self.layout == "rotate_h":
                field = field.flip((-2, -1))
            return enhance(z, field, self.gain)
        maps = self.evidence(x)
        w = weights(x, maps, salience)[self.layout]
        return enhance(z, w, self.gain)
