"""Local changes measured in two predictions of the same frozen VP denoiser."""

from . import cifar_refine as f, mechanism as m
from .drift import avg

RIDGE = (6 / 255) ** 2
LIMIT = 0.5
WINDOW = 3


def correction(q, reference, prediction):
    """Fit per-colour offsets and one common slope, evaluated at the output centre.

    For a 3x3 neighbourhood regress reference - prediction on centred prediction.
    The local contrast of q (not that of the prediction) carries the fitted slope.
    Return the two terms separately to support the mean-only control.
    """
    if q.shape != reference.shape or q.shape != prediction.shape or q.ndim != 4 or q.size(1) != 3:
        raise ValueError("Expected three matching NCHW RGB tensors")
    e = reference - prediction
    offset = avg(e, WINDOW)
    mean, var = m.moments(prediction, WINDOW)
    cov = avg(prediction * e, WINDOW) - mean * offset
    slope = (cov.mean(1, keepdim=True) / (var.mean(1, keepdim=True) + RIDGE)).clamp(-LIMIT, LIMIT)
    return offset, slope * (q - avg(q, WINDOW))


def align(q, reference, prediction):
    offset, contrast = correction(q, reference, prediction)
    return (q + (offset + contrast)).clamp(0, 1)


def purify(pur, a, method, z=None, guided=True):
    """RGB [0,1] -> RGB [0,1], with a single additional observation of the reconstruction."""
    q, anchor = f.reconstruct(pur, a, method, z, guided)
    return align(q, anchor, f.observe(pur, q))
