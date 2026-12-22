"""Exact small-coalition Shapley decomposition for offline image comparisons."""

import math

import torch
import torch.nn.functional as F


def indicators(size, *, device=None, dtype=torch.float32):
    if size not in range(1, 11):
        raise ValueError("Use one to ten regions")
    indices = torch.arange(2**size, device=device)
    bits = 1 << torch.arange(size, device=device)
    return ((indices[:, None] & bits) != 0).to(dtype)


def coefficients(size, *, device=None, dtype=torch.float64):
    """Each column maps coalition values to one player's exact contribution."""
    bits = indicators(size, device=device, dtype=torch.long)
    count = bits.sum(dim=1, keepdim=True) - bits
    scale = torch.tensor(
        [1 / (size * math.comb(size - 1, k)) for k in range(size)],
        device=device,
        dtype=dtype,
    )
    return (2 * bits - 1) * scale[count]


def decompose(values, size):
    """The coalition number is always the last dimension. All subsets are required."""
    if not values.is_floating_point() or values.shape[-1] != 2**size:
        raise ValueError("Expected one floating point outcome for each coalition")
    matrix = coefficients(size, device=values.device, dtype=values.dtype)
    return values @ matrix


def blend_masks(masks, width):
    """Partition of unity with the same classifier endpoints at each smoothing level."""
    if width < 1 or width % 2 == 0:
        raise ValueError("Use an odd smoothing width")
    if width == 1:
        return masks
    return F.avg_pool2d(masks, width, 1, width // 2, count_include_pad=False)


def hybrids(x, y, masks, subset):
    """Return a stack of counterfactual outputs. The masks are offline labels."""
    if (
        x.shape != y.shape
        or masks.shape[0] != x.shape[0]
        or masks.shape[1] != subset.shape[1]
    ):
        raise ValueError("Mismatched masks and observations")
    # B x K x H x W, for K subsets. Preserve the two exact endpoints.
    w = (subset @ masks.flatten(2)).view(len(x), len(subset), *x.shape[-2:])
    k = subset.sum(1)
    w = torch.where((k == masks.shape[1])[None, :, None, None], 1.0, w).clamp(0, 1)
    return torch.lerp(x, y, w)


def split_contributions(values, partial, player):
    """Owen value for a group split in two, with groups kept consecutive.

    partial[..., j, 0/1] contains each half separately added to the j-th
    predecessor set without the parent, in binary-index order.
    """
    size = (values.shape[-1] - 1).bit_length()
    if (
        player not in range(size)
        or values.shape[-1] != 2**size
        or partial.shape != (*values.shape[:-1], 2 ** (size - 1), 2)
    ):
        raise ValueError("Inconsistent subgroup measurements")
    without = indicators(size, device=values.device)[:, player] == 0
    weights = -coefficients(size, device=values.device, dtype=values.dtype)[
        without, player
    ]
    delta_to_parent = values[..., ~without] - values[..., without]
    diff = partial[..., 0] - partial[..., 1]
    return torch.stack(
        [(delta_to_parent + sign * diff) @ weights / 2 for sign in (1, -1)], -1
    )
