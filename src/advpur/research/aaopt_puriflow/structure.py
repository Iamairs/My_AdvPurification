"""MSTAR diagnostics: independent SSIM and contrast away from the top 1% responses.

All masks are derived from paired clean images after inference. The masks never enter a purifier.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from . import protocol as p, report


def local(x):
    for axis in (-2, -1):
        x = gaussian_filter1d(x, sigma=1.5, axis=axis, radius=5)
    return x[..., 5:-5, 5:-5]


def scale(x):
    n, h, w = x.shape
    return x.reshape(n, h//4, 4, w//4, 4).mean(axis=(2, 4))


def ssim(x, y):
    """FP64 Gaussian moments and population covariance, valid region only."""
    a, b = local(x), local(y)
    varx, vary = local(x*x)-a*a, local(y*y)-b*b
    cov = local(x*y)-a*b
    luminance = (2*a*b + .01**2)/(a*a+b*b+.01**2)
    contrast = (2*cov+.03**2)/(varx+vary+.03**2)
    return luminance*contrast, cov, varx, vary


def characterize(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    threshold = np.partition(x.reshape(len(x), -1), -round(x.shape[1]*x.shape[2]*.01), axis=1)
    threshold = threshold[:, -round(x.shape[1]*x.shape[2]*.01), None, None]
    near = maximum_filter(x >= threshold, size=(1, 11, 11))[:, 5:-5, 5:-5]
    score, cov, varx, vary = ssim(x, y)
    coarse, *_ = ssim(scale(x), scale(y))
    def mean(a, region):
        area = region.sum((1, 2))
        if (area <= 0).any():
            raise ValueError("Empty spatial diagnostic")
        return (a*region).sum((1, 2))/area
    def corr(region):
        return mean(cov, region)/np.sqrt(mean(varx, region)*mean(vary, region)).clip(min=1e-14)
    return dict(ssim64=score.mean((1, 2)), ssim_4x4=coarse.mean((1, 2)),
                near_fraction=near.mean((1, 2)), near_ssim=mean(score, near), far_ssim=mean(score, ~near),
                near_corr=corr(near), far_corr=corr(~near),
                far_std_ratio=np.sqrt(mean(vary, ~near)/mean(varx, ~near).clip(min=1e-14)),
                negative_fraction=(score<0).mean((1, 2)), far_negative_fraction=mean(score<0, ~near))


def run(partial=False):
    ds = "mstar"
    doc = p.DOC / ds
    cohort = p.r.sar.read_json(doc / "cohort.json")
    if partial:
        doc = p.root(ds) / "preview"
    names = list(p.r.sar.read_json(doc / "methods.json")["weights"])
    clean = report.payload(ds, cohort, "input", "clean")[0]["image"][:, 0].numpy()
    rows = []
    for name in names:
        current, gaps = [], []
        for route in p.ROUTES:
            batch = report.payload(ds, cohort, name, route)[0]
            y = batch["image"][:, 0].numpy()
            samples = [characterize(clean[i:i+20], y[i:i+20]) for i in range(0, len(y), 20)]
            info = {k:np.concatenate([s[k] for s in samples]) for k in samples[0]}
            gap = np.abs(batch["ssim"].numpy()-info["ssim64"])
            if gap.max() > 5e-5:
                raise ValueError((route, name, gap.max()))
            current.append(info)
            gaps.append(gap)
        for tag, idx in zip(report.ROUTE_KEY, report.slices(), strict=True):
            rows.append(dict(method=name, route=tag, max_ssim_error=float(np.max(gaps[idx])),
                             **{k:float(np.mean([v[k] for v in current[idx]])) for k in current[0]}))
        print(name, "SSIM %.4f near %.4f far %.4f coarse %.4f" % tuple(
              rows[-1][k] for k in ("ssim64", "near_ssim", "far_ssim", "ssim_4x4")), flush=True)
    report.store(doc / "structure.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    run(parser.parse_args().partial)
