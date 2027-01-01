"""Offline dose-matched controls. The deployment path uses only drift.purify."""

import torch
from . import drift


def norm(x):
    return x.square().mean((1, 2, 3), keepdim=True).sqrt()


def matched(h, y, p):
    u = h - y
    target = norm(p * u)
    global_weight = target / norm(u).clamp_min(1e-15)
    q = p.roll((p.size(2) // 2, p.size(3) // 2), (2, 3)).clamp_min(1e-5)
    low = torch.zeros_like(target)
    high = torch.full_like(target, 1e5)
    for _ in range(40):
        mid = (high + low) * 0.5
        under = norm((mid * q).clamp_max(1) * u) < target
        low, high = torch.where(under, mid, low), torch.where(under, high, mid)
    shifted = (high * q).clamp_max(1)
    return torch.lerp(y, h, global_weight), torch.lerp(y, h, shifted)


def variants(pack, full=True):
    a, b, y = (pack[k] for k in ("raw", "b", "wide"))
    h = (2 * b - a).clamp(0, 1)
    p = drift.retention(torch.minimum(h, y))
    out = dict(
        **pack,
        weak=h,
        min40=drift.fuse(h, y),
        min60=drift.fuse(h, y, 60),
        input40=drift.fuse(a, y),
        probe40=drift.fuse(b, y),
    )
    if full:
        out["min20"] = drift.fuse(h, y, 20)
        for k, m in (("pixel", h), ("prior", y), ("local", drift.avg(h))):
            out[k] = torch.lerp(y, h, drift.retention(m))
        out["global"], out["shifted"] = matched(h, y, p)
        for name in ("global", "shifted"):
            torch.testing.assert_close(norm(out[name] - y), norm(out["min40"] - y), atol=2e-6, rtol=0.0)
    return out
