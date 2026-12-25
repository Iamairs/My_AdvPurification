"""Spatially shared image controls, independent of target position or angle."""
import math

import torch
from torch.nn import functional as F


def gaussian(x, sigma):
    radius = math.ceil(3*sigma)
    a = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    w = torch.softmax(-.5*(a/sigma).square(), 0)
    padded = F.pad(x, (radius,)*4, mode="reflect")
    return F.conv2d(F.conv2d(padded, w.view(1, 1, 1, -1)), w.view(1, 1, -1, 1))


def wiener(x, width=5):
    mean = lambda t: F.avg_pool2d(F.pad(t, (width//2,)*4, mode="reflect"), width, 1)
    mu = mean(x)
    variance = (mean(x.square())-mu.square()).clamp_min(0)
    noise = variance.mean((2, 3), keepdim=True)
    return mu + (x-mu)*(variance-noise).relu()/variance.clamp_min(1e-8)


def median(x, width=3):
    patch = F.pad(x, (width//2,)*4, mode="reflect").unfold(2, width, 1).unfold(3, width, 1)
    return patch.flatten(-2).median(-1).values


def corrupt(process, x, noise, level):
    t = torch.full((len(x),), level-1, device=x.device, dtype=torch.long)
    return process.q_sample(2*x-1, t, noise=noise), t


def transform(method, pur, x, noise):
    if method == "raw":
        return x
    mode, size = method.split("_")
    if mode == "gauss":
        return gaussian(x, float(size)).clamp(0, 1)
    if mode == "median":
        return median(x, int(size))
    if mode == "wiener":
        return wiener(x, int(size)).clamp(0, 1)
    if mode == "add":
        return (x+noise*(float(size)/255)).clamp(0, 1)
    state, t = corrupt(pur.process, x, noise, int(size))
    if mode == "q":
        return ((state+1)*.5).clamp(0, 1)
    if mode != "dm":
        raise ValueError(method)
    pred = pur.process.p_mean_variance(pur.noise_model, state, t, clip_denoised=True)
    return ((pred["pred_xstart"]+1)*.5).clamp(0, 1)
