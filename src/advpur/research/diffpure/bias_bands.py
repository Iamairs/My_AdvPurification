"""Orthogonal low-frequency projections for a finite grayscale chip."""

from functools import lru_cache
import math

import torch


@lru_cache(maxsize=16)
def dct_basis(n, device, dtype):
    row = torch.arange(n, device=device, dtype=dtype)[:, None]
    col = torch.arange(n, device=device, dtype=dtype)[None, :]
    basis = torch.cos(math.pi * row * (col + 0.5) / n) * (2 / n) ** 0.5
    basis[0] *= 2**-0.5
    return basis


def radial_dct(x, low=0.0, high=1 / 8, *, keep_dc=False):
    """Project onto frequencies in [low, high]; cutoffs may be scalar or per-chip."""
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("Expected a floating-point NCHW tensor")
    h, w = x.shape[-2:]
    a = dct_basis(h, x.device, x.dtype)
    b = dct_basis(w, x.device, x.dtype)
    radial = (
        (torch.arange(h, device=x.device, dtype=x.dtype)[:, None] / (2 * h)).square()
        + (torch.arange(w, device=x.device, dtype=x.dtype)[None, :] / (2 * w)).square()
    ).sqrt()
    lo, hi = (
        torch.as_tensor(k, device=x.device, dtype=x.dtype).reshape(-1, 1, 1, 1)
        for k in (low, high)
    )
    if lo.numel() not in (1, len(x)) or hi.numel() not in (1, len(x)):
        raise ValueError("Supply scalar or one cutoff per chip")
    mask = (radial >= lo) & (radial <= hi)
    if not keep_dc:
        mask = mask & (radial > 0)
    coeff = a @ x @ b.T
    return a.T @ (coeff * mask) @ b


def fourier_annulus(reference, low, high):
    """Build an orthogonal projector on (low, high] in cycles per pixel."""
    h, w = reference.shape[-2:]
    fy = torch.fft.fftfreq(h, device=reference.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=reference.device)[None, :]
    radius = (fy.square() + fx.square()).sqrt()
    mask = (radius > low) & (radius <= high)

    def project(x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * mask, s=(h, w))

    return project


def dct_medium(x):
    return radial_dct(x, high=1 / 8) - radial_dct(x, high=1 / 32)


def protect_medium(base, medium_edit, *, finite_chip=False):
    """Keep the proposed medium-band edit in its band while reducing contrast motion."""
    from .profile_projection import protect_shape

    project = dct_medium if finite_chip else fourier_annulus(medium_edit, 1 / 32, 1 / 8)
    return protect_shape(base, medium_edit, subspace=project)


class BandSeparatedPurifier(torch.nn.Module):
    """Coarse correction plus an optional structure-preserving medium-band correction."""

    def __init__(self, purifier, estimator, medium=True, long_estimator=None):
        super().__init__()
        self.purifier = purifier
        self.estimator = estimator
        self.medium = medium
        self.long_estimator = long_estimator

    def forward(self, x, **kwargs):
        decoded = self.purifier(x, **kwargs)
        finite_chip = self.long_estimator is not None
        if self.medium or not finite_chip:
            raw = self.estimator(x) * 2
        if finite_chip:
            broad = radial_dct(2 * self.long_estimator(x), high=1 / 32)
        else:
            broad = fourier_annulus(raw, 0, 1 / 32)(raw)
        coarse = decoded - broad
        if self.medium:
            mid = (
                dct_medium(-raw)
                if finite_chip
                else fourier_annulus(raw, 1 / 32, 1 / 8)(-raw)
            )
            coarse = coarse + protect_medium(
                coarse.clamp(0, 1), mid, finite_chip=finite_chip
            )
        return coarse.clamp(0, 1)
