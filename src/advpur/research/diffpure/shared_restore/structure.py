"""Spatial structure measurements for SAR magnitude images. For evaluation only."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ..reference_mechanism import image_measures as im


def subband_strength(magnitude, phase):
    """Geometric mean of four local RMS envelopes, two complementary half bands per axis.

    The two planes must already have the same orientation. The sign of phase swaps
    the halves but does not change the geometric mean. DC and Nyquist bins are
    shared equally. This is a relative support proxy, not a phase reconstruction.
    """
    if magnitude.ndim != 2 or phase.shape != magnitude.shape or min(phase.shape) < 8:
        raise ValueError("Invalid pair of SAR planes")
    if (not np.isfinite(phase).all() or not np.isfinite(magnitude).all() or magnitude.min() < 0
            or phase.min() < 0 or phase.max() >= 2*np.pi or not magnitude.max()):
        raise ValueError("Unexpected amplitude or phase range")
    field = magnitude.astype(np.float64)*np.exp(1j*phase.astype(np.float64))
    spectral = np.fft.fft2(field)
    power = np.square(np.abs(spectral))
    h, w = field.shape
    support = np.abs(np.fft.fftfreq(h))[:, None] < .25
    central = support & (np.abs(np.fft.fftfreq(w))[None] < .25)
    mass = float(power[central].sum()/power.sum())
    logs = []
    for axis, n in enumerate((h, w)):
        sign = np.sign(np.fft.fftfreq(n))
        if n % 2 == 0:
            sign[n//2] = 0.
        sign = sign[:, None] if axis == 0 else sign[None]
        u = np.fft.ifft2(.5*(1+sign)*spectral)
        for part in (u, field-u):
            patch = np.pad(np.square(np.abs(part)), 1, mode="reflect")
            energy = sum(patch[i:i+h, j:j+w] for i in range(3) for j in range(3))/9
            logs.append(np.log(np.maximum(energy, 1e-20)))
    return np.exp(sum(logs)/8), mass


def support_mask(magnitude, phase, size=128):
    strength, mass = subband_strength(magnitude, phase)
    resized = Image.fromarray(strength.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR)
    q = np.asarray(resized)
    k = round(q.size*.02)
    return torch.from_numpy(q >= np.partition(q.ravel(), -k)[-k]).unsqueeze(0), mass


def mean_map(x, k):
    return F.avg_pool2d(F.pad(x, (k//2,)*4, mode="reflect"), k, stride=1)


def spread(x):
    return x.flatten(1).square().mean(1).sqrt()*255


def masked_rms(x, mask):
    w = mask.to(x)
    return ((x.square()*w).flatten(1).sum(1)/w.flatten(1).sum(1).clamp_min(1)).sqrt()*255


def masks(clean, support):
    if clean.shape != support.shape or support.dtype != torch.bool or clean.size(1) != 1:
        raise ValueError("Need one registered frequency support per query")
    near = F.max_pool2d(support.float(), 25, stride=1, padding=12).bool()
    # Nearby low-return regions can include clutter, so we do not call this ground-truth shadow.
    low = mean_map(clean, 5).masked_fill(~near, torch.inf)
    k = round(.02*clean.size(2)*clean.size(3))
    threshold = low.flatten(1).topk(k, largest=False).values[:, -1]
    dark = near & (low <= threshold[:, None, None, None]) & ~support
    if not (support.flatten(1).any(1) & dark.flatten(1).any(1)).all():
        raise ValueError("Empty evaluation region")
    return dark


def evaluate(image, clean, observed, support, dark):
    if image.shape != clean.shape or image.shape != observed.shape:
        raise ValueError("Incompatible image sizes")
    if not torch.isfinite(image).all() or image.max() > 1 or image.min() < 0:
        raise ValueError("Expected finite [0,1] outputs")
    error = image-clean
    contrast_error = mean_map(error, 5)-mean_map(error, 17)
    near = F.max_pool2d(support.float(), 11, stride=1, padding=5).bool()
    # Clean-only target weighting. No clean tensor or mask is passed back to the model.
    return dict(**im.measures(image, clean), stable_rmse=masked_rms(error, support),
                dark_rmse=masked_rms(error, dark), contrast_rmse=masked_rms(contrast_error, near),
                low_rmse=spread(mean_map(error, 9)), detail_rmse=spread(error-mean_map(error, 5)),
                displacement=spread(image-observed))
