"""Project a learned bias correction away from measured contrast-shape changes."""

import torch
import torch.nn.functional as F


def sum_box(x, kernel):
    half = kernel // 2
    row = F.avg_pool2d(x, (1, kernel), 1, (0, half))
    return F.avg_pool2d(row, (kernel, 1), 1, (half, 0)) * kernel**2


class ProfileTangent:
    """Linearized normalized bright and dark maps at a fixed image."""

    def __init__(self, image):
        if image.shape[1] != 1 or any(n % 8 for n in image.shape[-2:]):
            raise ValueError("Expected a single channel and dimensions divisible by 8")
        ones = torch.ones_like(image[:1])
        self.n5 = sum_box(ones, 5)
        self.n17 = sum_box(ones, 17)
        c = self.contrast(image)
        signed = torch.cat([c, -c], 1)
        self.active = (signed > 0).to(image)
        maps = F.avg_pool2d(signed.relu(), 8)
        self.unit = F.normalize(maps.flatten(2), dim=2).reshape_as(maps)

    def contrast(self, x):
        return sum_box(x, 5) / self.n5 - sum_box(x, 17) / self.n17

    def tangent_only(self, pooled):
        component = (pooled * self.unit).sum((2, 3), keepdim=True)
        return pooled - component * self.unit

    def call(self, pixel_edit):
        c = self.contrast(pixel_edit)
        signed = torch.cat([c, -c], 1)
        return self.tangent_only(F.avg_pool2d(self.active * signed, 8))

    def transpose(self, shape_edit):
        raw = self.tangent_only(shape_edit)
        distribute = (
            raw.repeat_interleave(8, 2).repeat_interleave(8, 3) * self.active / 64
        )
        field = distribute[:, 0:1] - distribute[:, 1:2]
        return sum_box(field / self.n5, 5) - sum_box(field / self.n17, 17)


def dot(x, y):
    return (x * y).sum((1, 2, 3), keepdim=True)


def protect_shape(image, edit, scale=1 / 1024, iterations=12, subspace=None):
    """Solve min_d ||d-edit||² + ||Jd||²/scale, optionally in an orthogonal subspace."""
    if scale <= 0 or iterations <= 0:
        raise ValueError("Projection scale and iteration count must be positive")
    # Linearize shape at the current image. Preserve its dependence on the input.
    tangent = ProfileTangent(image)
    if subspace is not None:
        edit = subspace(edit)

    def projected_adjoint(coefs):
        lifted = tangent.transpose(coefs)
        return subspace(lifted) if subspace is not None else lifted

    rhs = tangent.call(edit)
    coefficients = torch.zeros_like(rhs)
    res = rhs
    direction = res
    rs = dot(res, res)
    for _ in range(iterations):
        action = scale * direction + tangent.call(projected_adjoint(direction))
        step = rs / dot(direction, action).clamp_min(1e-20)
        coefficients = coefficients + step * direction
        res = res - step * action
        next_rs = dot(res, res)
        direction = res + (next_rs / rs.clamp_min(1e-20)) * direction
        rs = next_rs

    return edit - projected_adjoint(coefficients)
