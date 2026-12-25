"""Paired image differences and orthogonal frequency controls in displayed gray levels."""
import torch
from torch.nn import functional as F


def split_edit(delta, cutoff=.125):
    if not 0 < cutoff < .5 or delta.ndim != 4:
        raise ValueError("Expected 4-D images and a spatial cutoff between 0 and Nyquist")
    h, w = delta.shape[-2:]
    fy = torch.fft.fftfreq(h, device=delta.device)
    fx = torch.fft.rfftfreq(w, device=delta.device)
    keep = fy[:, None].square()+fx.square() <= cutoff**2
    low = torch.fft.irfft2(torch.fft.rfft2(delta)*keep, s=(h, w))
    return low, delta-low


def size(x):
    return x.flatten(1).square().mean(1).sqrt()*255


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1))


def toward(start, end, target):
    """Positive cosine points toward the target. Positive MSE delta means moving away overall."""
    vector = (end-start).double().flatten(1)*255
    missing = (target-start).double().flatten(1)*255
    cost = vector.square().mean(1)
    benefit = 2*(vector*missing).mean(1)
    diff = (missing-vector).square().mean(1)-missing.square().mean(1)
    torch.testing.assert_close(diff, cost-benefit, rtol=1e-8, atol=1e-8)
    return dict(cos=cosine(vector, missing), cost=cost, benefit=benefit, mse_delta=diff,
                closer=(diff < 0).float())
