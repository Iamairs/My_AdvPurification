"""Offline decomposition into RGB subspaces and orthonormal DCT-II bands."""

import math
import torch

from advpur.research.diffpure.paired_displacement.cifar_channels import intensity


def orthogonal(x):
    g = intensity(x)
    return g, x - g


def basis(like):
    if like.ndim != 4 or like.shape[1:] != (3, 32, 32):
        raise ValueError("Expected 32x32 RGB")
    index = torch.arange(32, dtype=like.dtype, device=like.device)
    mat = torch.cos((math.pi / 32) * index[:, None] * (index + 0.5)) * 0.25
    mat[0] /= math.sqrt(2)
    radius2 = index[:, None].square() + index.square()
    return mat, radius2


def transform(x, mat):
    signal = mat @ (255 * x) @ mat.T
    return torch.stack(orthogonal(signal), dim=1)


def split_product(a, b, radius2):
    # Per-band contribution to the spatial mean, not energy per coefficient in that band.
    v = (a * b).mean(dim=2)
    return torch.stack(
        [
            (v * mask).mean((-1, -2))
            for mask in (radius2 < 16**2, (radius2 >= 16**2) & (radius2 < 24**2), radius2 >= 24**2)
        ],
        dim=-1,
    )


def analyze(views, clean, x, subset):
    mat, radius2 = basis(x)
    delta = transform(views["raw"] - x, mat)
    out = {}
    for name in subset:
        t = transform(views[name] - x, mat)
        w = transform(views[name] - clean[name], mat)
        u = t - w
        row = dict(
            total=split_product(t, t, radius2),
            response=split_product(w, w, radius2),
            clean=split_product(u, u, radius2),
            dot=split_product(w, delta, radius2),
        )
        torch.testing.assert_close(
            row["total"].sum((1, 2)),
            ((views[name] - x) * 255).square().mean((1, 2, 3)),
            rtol=2.0e-5,
            atol=2.0e-5,
        )
        out[name] = {k: v.tolist() for k, v in row.items()}
    return out
