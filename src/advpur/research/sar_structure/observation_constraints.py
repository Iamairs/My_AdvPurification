"""Budget-certified local brightness-order constraints for grayscale SAR chips."""
from __future__ import annotations

import torch


def relation_coefficients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return non-overlapping 2x2 means and three orthonormal signed contrasts."""
    if image.ndim != 4 or image.shape[1] != 1 or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("Expected even-sized BCHW grayscale images")
    # After height unfolding, the original width axis is now second-to-last.
    p = image.unfold(-2, 2, 2).unfold(-2, 2, 2)
    a, b, c, d = p[..., 0, 0], p[..., 0, 1], p[..., 1, 0], p[..., 1, 1]
    mean = (a + b + c + d) * 0.25
    contrasts = torch.stack(((a + c - b - d) * 0.5,
                             (a + b - c - d) * 0.5,
                             (a + d - b - c) * 0.5), dim=1)
    return mean, contrasts


def certified_bounds(observed: torch.Tensor, epsilon: float):
    """Exact interval bounds on each contrast for any clean image within L-infinity epsilon."""
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    lo, hi = (observed - epsilon).clamp(0, 1), (observed + epsilon).clamp(0, 1)
    mean, _ = relation_coefficients(observed)
    lower, upper = [], []
    # Coefficients are (+,+,-,-), (+,+,-,-), (+,-,-,+) in pixel order.
    weights = ((.5, -.5, .5, -.5), (.5, .5, -.5, -.5), (.5, -.5, -.5, .5))
    for w in weights:
        low = torch.zeros_like(mean)
        high = torch.zeros_like(mean)
        for y, x, weight in ((0, 0, w[0]), (0, 1, w[1]), (1, 0, w[2]), (1, 1, w[3])):
            pixel_lo = lo[..., y::2, x::2]
            pixel_hi = hi[..., y::2, x::2]
            low = low + weight * (pixel_lo if weight > 0 else pixel_hi)
            high = high + weight * (pixel_hi if weight > 0 else pixel_lo)
        lower.append(low)
        upper.append(high)
    return mean, torch.stack(lower, dim=1), torch.stack(upper, dim=1)


def project_relations(prediction: torch.Tensor, observed: torch.Tensor, epsilon: float,
                      mode: str = "minimum") -> torch.Tensor:
    """Project the three certifiable contrasts, preserving each block mean."""
    if prediction.shape != observed.shape:
        raise ValueError("prediction and observation shapes differ")
    if mode not in {"minimum", "copy"}:
        raise ValueError("mode must be 'minimum' or 'copy'")
    _, lower, upper = certified_bounds(observed, epsilon)
    mean, predicted = relation_coefficients(prediction)
    _, observed_contrasts = relation_coefficients(observed)
    determined_positive, determined_negative = lower > 0, upper < 0
    if mode == "minimum":
        corrected = torch.where(determined_positive, torch.maximum(predicted, lower), predicted)
        corrected = torch.where(determined_negative, torch.minimum(corrected, upper), corrected)
    else:
        corrected = torch.where(determined_positive | determined_negative, observed_contrasts, predicted)
    a, b, c = corrected.unbind(dim=1)
    # The contrast basis is orthonormal and orthogonal to the block mean.
    pixels = (mean + .5*a + .5*b + .5*c,
              mean - .5*a + .5*b - .5*c,
              mean + .5*a - .5*b - .5*c,
              mean - .5*a - .5*b + .5*c)
    out = torch.empty_like(prediction)
    out[..., 0::2, 0::2] = pixels[0]
    out[..., 0::2, 1::2] = pixels[1]
    out[..., 1::2, 0::2] = pixels[2]
    out[..., 1::2, 1::2] = pixels[3]
    return out


from ...common.models.diffusion import DiffusionPurifier


class ObservationConstraintPurifier(DiffusionPurifier):
    """Fixed input reference; correction precedes the upstream pixel clipping."""
    def __init__(self, *args, epsilon=8 / 255, constraint="none", telemetry=None, **kwargs):
        super().__init__(*args, **kwargs)
        if constraint not in {"none", "final", "step", "copy"}:
            raise ValueError("Unknown constraint group")
        if self.rounds != 1 or self.sampling.get("resize_to_model", True):
            raise ValueError("First experiment requires one round without resizing")
        self.epsilon, self.constraint, self.telemetry = epsilon, constraint, telemetry

    def _denoised_fn(self, observed):
        reference = (observed + 1) * .5

        def apply(predicted):
            image = (predicted + 1) * .5
            corrected = (project_relations(image, reference, self.epsilon,
                                          "copy" if self.constraint == "copy" else "minimum")
                         if self.constraint in {"step", "copy"} else image)
            if self.telemetry is not None:
                self.telemetry(image, corrected, corrected.clamp(0, 1), reference)
            # No round trip in the disabled path: preserve exact upstream arithmetic.
            return corrected * 2 - 1 if self.constraint in {"step", "copy"} else predicted
        return apply if self.constraint in {"step", "copy", "final"} or self.telemetry is not None else None

    def forward(self, x):
        output = super().forward(x)
        if self.constraint == "final":
            output = project_relations(output, x, self.epsilon).clamp(0, 1)
        return output
