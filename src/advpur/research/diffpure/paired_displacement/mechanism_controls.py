"""Offline matched-dose controls and fixed readouts of cached trajectories."""

import torch
from . import mechanism as m, drift


def matched_end(y, d, wide):
    # The displacement norm after clipping is monotone in the positive scale.
    target = m.rms(wide - y)
    low = torch.zeros_like(target)
    high = torch.full_like(target, 256.0)
    for _ in range(32):
        mid = (low + high) * 0.5
        under = m.rms((y + mid * d).clamp(0, 1) - y) < target
        low, high = torch.where(under, mid, low), torch.where(under, high, mid)
    out = (y + high * d).clamp(0, 1)
    torch.testing.assert_close(m.rms(out - y), target, rtol=0.0, atol=2.0e-6)
    return out


def shrink(p, n):
    # Local-reliability comparison at 9234d1c, 5x5, "negative".
    avg, half = (p + n) * 0.5, (p - n) * 0.5
    v, h = m.moments(avg)[1], m.moments(half)[1]
    proposal = avg + ((h - v).relu() / (v + h).clamp_min(1.0e-8)) * half
    mu, s = m.moments(proposal)
    return (mu + ((v + h + 1.0e-8) / (s + 1.0e-8)).sqrt() * (proposal - mu)).clamp(0, 1)


def views(pack, mass):
    a, p, n, d = (pack[k] for k in ("raw", "wide", "other", "dp"))
    stable = (d + pack["dn"]) * 0.5
    mu, var = m.target(p, n)
    ref = pack["t119"]
    end = (p + n) * 0.5
    out = dict(
        raw=a,
        wide=p,
        other=n,
        mean=end,
        shrink=shrink(p, n),
        endpoint_texture=m.project(end, mu, var),
        mid=m.restore(pack),
        early=m.restore(pack, 100),
        first=m.project(ref, mu, var),
        candidate=m.closest(ref, mu, var),
        first_only=ref,
        input_texture=m.closest(a, mu, var),
        shifted_texture=m.closest(ref.roll((a.size(-2) // 2, a.size(-1) // 2), (2, 3)), mu, var),
    )
    if "plain" in pack:
        y = pack["plain"]
        out.update(
            plain=y,
            entry=pack["entry"],
            shifted=pack["shifted"],
            even=pack["even"],
            direct=(a + mass * d).clamp(0, 1),
            direct2=(a + 2 * d).clamp(0, 1),
            weak=(a + 2 * stable).clamp(0, 1),
            end_one=(y + d).clamp(0, 1),
            end_mass=(y + mass * d).clamp(0, 1),
            end_rms=matched_end(y, d, p),
            end_even=(y + mass * m.match(stable, d)).clamp(0, 1),
            end_odd=(y + mass * m.match(d - stable, d)).clamp(0, 1),
        )
        if "b" in pack:
            out["min40"] = drift.fuse((2 * pack["b"] - a).clamp(0, 1), p)
    return out


def directions(pack):
    d = pack["dp"]
    e = (d + pack["dn"]) * 0.5
    return dict(
        positive=d,
        stable=e,
        odd=d - e,
        shared=pack["shared_d"],
        shifted=e.roll((e.size(-2) // 2, e.size(-1) // 2), (2, 3)),
    )


def metrics(v, clean_v, a, x):
    desired = x - a
    denom = desired.flatten(1).square().sum(1)
    if not (denom > 0).all():
        raise ValueError("Zero perturbation, revise directional denominator")

    def score(d):
        dot = (d * desired).flatten(1).sum(1)
        cosine = dot / (denom.sqrt() * d.flatten(1).norm(dim=1).clamp_min(1.0e-12))
        return cosine, dot / denom

    cosine, frac = score(v)
    response = v - clean_v
    pair, paired_frac = score(response)
    return dict(
        cos=cosine,
        positive=(cosine > 0).float(),
        fraction=frac,
        pair_cos=pair,
        pair_fraction=paired_frac,
        rms=255 * m.rms(v).flatten(),
        clean_rms=255 * m.rms(clean_v).flatten(),
        response_rms=255 * m.rms(response).flatten(),
        better=(m.rms((a + v).clamp(0, 1) - x) < m.rms(desired)).float().flatten(),
    )
