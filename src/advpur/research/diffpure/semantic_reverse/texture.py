"""Analysis-only recombinations of two trajectories. No ground truth is an input."""
import math

import torch


def basis(like):
    n = like.shape[-1]
    if like.shape[-2] != n or n < 4:
        raise ValueError("Square images required")
    r = torch.arange(n, device=like.device, dtype=torch.float64)
    mat = torch.cos((math.pi/n)*r[:, None]*(r+.5)[None, :])*math.sqrt(2/n)
    mat[0] /= math.sqrt(2)
    return mat, (r[:, None]**2+r[None, :]**2 >= (n/2)**2)


def split(value, transform):
    mat, high = transform
    d = value.double()
    low = (mat.T@(((mat@d)@mat.T)*(~high)))@mat
    return low.to(value), (d-low).to(value)


def variants(first, mean, sign, transform):
    if (first.shape != mean.shape or first.shape != sign.shape or
            not torch.all(sign.abs() == 1) or first.ndim != 4 or first.size(1) != 1):
        raise ValueError("Expected registered images and binary signs")
    diff = first-mean
    second = mean-diff
    if second.amin() < -1e-6 or second.amax() > 1+1e-6:
        raise ValueError("Recovered second draw outside display domain")
    low, high = split(diff, transform)
    center = mean.mean((-2, -1), keepdim=True)
    var = lambda x: x.var((-2, -1), correction=0, keepdim=True)
    scale = ((var(first)+var(second))/(2*var(mean).clamp_min(1e-12))).sqrt()
    return dict(first=first, second=second, mean=mean, scale=center+(mean-center)*scale,
                sign=mean+diff*sign, roll=mean+diff.roll(first.shape[-1]//2, -1),
                low=mean+low, high=mean+high)
