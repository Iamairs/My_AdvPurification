"""Research-only refinement of three CIFAR-10 antithetic reconstructions.

Input and output are [0,1] RGB. No classifiers, labels or clean counterparts here.
"""

import torch
from . import cifar_texture as rgb, mechanism as m
from .drift import avg

LEVEL = 35
STEP = 6 / 255
EPS = 1.0e-7
METHODS = ("variance", "adaptive", "middle")


def observe(pur, a, t=LEVEL):
    """Treat the observation itself as a noisy image at the given VP scale."""
    clock = torch.full((len(a),), t, dtype=torch.long, device=a.device)
    state = pur.process.q_sample(2 * a - 1, clock, noise=torch.zeros_like(a))
    pred = pur.process.p_mean_variance(pur.noise_model, state, clock, clip_denoised=True)["pred_xstart"]
    return (pred + 1) * 0.5


def probe(pur, a, z):
    return dict(anchor=observe(pur, a), plus=observe(pur, a + STEP * z), minus=observe(pur, a - STEP * z))


def sigma(pur, t):
    bar = float(pur.process.alphas_cumprod[t])
    return 0.5 * ((1 - bar) / bar) ** 0.5


def covariance(u, v):
    return avg(u * v, 5) - avg(u, 5) * avg(v, 5)


def unit(x, orthogonal_to=None):
    """Normalize a texture after optional regression on a local intensity profile."""
    mu, var = m.moments(x)
    centered = x - mu
    if orthogonal_to is not None:
        mean, energy = m.moments(orthogonal_to)
        cov = covariance(x, orthogonal_to)
        beta = cov / energy.clamp_min(EPS)
        centered = centered - beta * (orthogonal_to - mean)
        var = var - beta * cov
    return centered / var.clamp_min(EPS).sqrt()


def root(x):
    return torch.where(x > 0, x.clamp_min(1.0e-14).sqrt(), 0.0)


def coefficient(z, probe_diff, h, sigma_top):
    """Local finite-response proxy. No claim of unbiasedness for adversarial input."""

    def pooled(x):
        return avg(x, 9).mean(1, keepdim=True)

    observed = pooled(z * probe_diff)
    remaining = pooled(z * z) - pooled(z * h) / sigma_top
    return (observed / remaining.clamp_min(0.4)).clamp(0, 0.5)


def parts(a, z, p, n, mid, obs, sigma_top):
    mean, h = (p + n) * 0.5, (p - n) * 0.5
    smooth, v = m.moments(mean)
    lost = m.moments(h)[1]
    total = v + lost
    slope = (obs["plus"] - obs["minus"]) / (2 * STEP)
    alpha = coefficient(z, slope, h, sigma_top)
    core = obs["anchor"] + alpha * (mean - a)
    contrast = (h - avg(h, 3)).abs()
    mu, U = m.moments(core)
    return dict(
        mean=mean,
        h=h,
        mid=mid,
        alpha=alpha,
        core=core,
        contrast=contrast,
        mu=mu,
        U=U,
        total=total,
        smooth=smooth,
        lost=lost,
        amp=root(lost),
        power=v,
    )


def timing(s, ref, weight=0.5, stat=0.5):
    q = torch.lerp(s["core"], ref, weight)
    mu = torch.lerp(s["mu"], s["smooth"], stat)
    v = torch.lerp(s["U"], s["total"], stat)
    return m.project(q, mu, v)


def components(a, s, method):
    """Return base and added texture before final clipping."""
    core, h = s["core"], s["contrast"]
    if method == "variance":
        return core, 0.20 * s["amp"] * unit(h, core)
    if method == "adaptive":
        frac = (s["lost"] / s["total"].clamp_min(EPS)).clamp(0, 1)
        w = 2 * root(frac * (1 - frac))
        return core + s["alpha"] * (core - a), 0.25 * w * s["amp"] * unit(h)
    if method == "middle":
        return timing(s, 2 * s["mid"] - s["mean"]), 0.20 * s["amp"] * unit(h)
    raise ValueError(method)


def combine(a, s, method):
    base, detail = components(a, s, method)
    return (base + detail).clamp(0, 1)


def decompose(pur, a, method, z=None, guided=True):
    """Share both complete trajectories and the reference across reconstruction controls."""
    if method not in METHODS or pur.noise_steps != 100:
        raise ValueError("Expected one of the three methods at level 100")
    if a.ndim != 4 or a.shape[1:] != (3, 32, 32):
        raise ValueError("Expected CIFAR-10 RGB NCHW")
    z = torch.randn_like(a) if z is None else z
    p, n, mid = rgb.paths(pur, a, z, guided)
    obs = probe(pur, a, z)
    s = parts(a, z, p, n, mid, obs, sigma(pur, 99))
    u, d = components(a, s, method)
    return u, d, obs["anchor"]


def reconstruct(pur, a, method, z=None, guided=True):
    """Return the reconstruction and its already computed intensity reference."""
    u, d, b = decompose(pur, a, method, z, guided)
    return (u + d).clamp(0, 1), b


def purify(pur, a, method, z=None, guided=True):
    return reconstruct(pur, a, method, z, guided)[0]
