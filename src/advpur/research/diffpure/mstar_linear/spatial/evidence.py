"""Learn location-shared spatial observations from the same U-Net's calibrated first estimate."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import first_geometry as fg

SCALES = (1, 5, 13)
CHANNELS = 3*len(SCALES)
PIXELS = 256
PENALTY = 1.e-4
FIT_SEED = 30214


def smooth(x, width):
    return x if width == 1 else F.avg_pool2d(x, width, 1, width//2, count_include_pad=False)


def gradient(x, dim):
    """Central difference with replicated endpoints, differentiable even under strict CUDA."""
    length = x.size(dim)
    high = torch.cat((x.narrow(dim, 1, length-1), x.narrow(dim, length-1, 1)), dim)
    low = torch.cat((x.narrow(dim, 0, 1), x.narrow(dim, 0, length-1)), dim)
    return .5*(high-low)


def structure(x):
    """Grayscale and signed gradients at the same pixel at each of three scales."""
    stack = torch.cat([smooth(x, s) for s in SCALES], 1)
    return torch.cat((stack, gradient(stack, -1), gradient(stack, -2)), 1)


def descriptor(x):
    parts = [structure(x)]
    for width in (3, 7, 15):
        mean = smooth(x, width)
        spread = (smooth(x*x, width)-mean.square()).clamp_min(1.e-8).sqrt()
        parts.extend([mean, spread])
    return torch.cat(parts, 1)


def first(pur, x, z, gain):
    """100/180, with the subtraction coefficient calibrated on the original 500 training pairs."""
    if x.shape != z.shape or x.ndim != 4 or x.shape[1] != 1 or not -1 < gain < 0:
        raise ValueError("Expected calibrated grayscale input with one matched field")
    low, high = (fg.sigma(pur.process, level) for level in (100, 180))
    t = torch.full((len(x),), 179, dtype=torch.long, device=x.device)
    state = pur.process.q_sample(2*x-1, t, noise=z*(low/high))
    noise = pur.noise_model(state, t)[:, :1]
    return (x+low*z-(high/(1-gain))*noise).clamp(0, 1)


def observe(pur, x, z, gain):
    return (first(pur, x, z, gain)+first(pur, x, -z, gain))*.5


def locations(x, seed=FIT_SEED):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(x.size(-1)*x.size(-2), (len(x), PIXELS), generator=gen)


def gather(x, indices):
    if len(x) != len(indices):
        raise ValueError("Misaligned sample locations")
    ids = indices.to(x.device)[:, None].expand(-1, x.size(1), -1)
    return x.flatten(2).gather(2, ids).transpose(1, 2).flatten(0, 1)


def ridge(inputs, target):
    """Fit affine regression on pooled pixels; the fitted map is a shared 1x1 convolution."""
    if inputs.ndim != 2 or target.ndim != 2 or len(inputs) != len(target):
        raise ValueError("Invalid training matrix")
    x, y = inputs.double(), target.double()
    scale = x.std(0, unbiased=False).clamp_min(1.e-5)
    mu = x.mean(0)
    z = (x-mu)/scale
    gram = z.T @ z
    gram.diagonal().add_(PENALTY*len(x))
    weights = torch.linalg.solve(gram, z.T @ (y-y.mean(0)))/scale[:, None]
    if not torch.isfinite(weights).all():
        raise ValueError("Invalid spatial regression")
    return weights.T.contiguous().float(), (y.mean(0)-mu @ weights).float()


def apply_map(x, fit):
    weights, bias = fit
    return F.conv2d(x, weights.to(x)[:, :, None, None], bias.to(x))


def predict(raw, views, calibration):
    """Return a signed, uncertainty-weighted local difference from this input, never a class."""
    if len(views) != 2 or any(v.shape != raw.shape for v in views):
        raise ValueError("Two independently paired views per image are required")
    one, two = [apply_map(descriptor(v), calibration["map"]) for v in views]
    mean = .5*(one+two)
    spread = .25*(one-two).square()
    err = calibration["variance"].to(raw)[None, :, None, None]
    confidence = err/(err+spread)
    return confidence*(mean-structure(raw)), mean, confidence


def shuffle(x, size=16):
    """A fixed permutation of non-overlapping blocks, applied equally to both fields."""
    b, c, h, w = x.shape
    if h % size or w % size or h*w <= size*size:
        raise ValueError("Incompatible spatial grid")
    blocks = x.reshape(b, c, h//size, size, w//size, size).transpose(3, 4).reshape(b, c, -1, size, size)
    order = torch.randperm(blocks.shape[2], generator=torch.Generator().manual_seed(FIT_SEED+1))
    return blocks[:, :, order.to(x.device)].reshape(b, c, h//size, w//size, size, size).transpose(3, 4).reshape_as(x)


def match_change(candidate, reference, base):
    """Diagnostic only. Match each map's RMS relative to the input-only estimate."""
    if candidate.shape != reference.shape or base.shape != candidate.shape:
        raise ValueError("Expected registered contrasts")
    delta = candidate-base
    scale = (reference-base).flatten(2).norm(dim=2)/delta.flatten(2).norm(dim=2).clamp_min(1.e-9)
    return base+delta*scale[:, :, None, None]
