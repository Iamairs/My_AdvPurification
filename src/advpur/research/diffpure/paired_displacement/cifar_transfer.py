"""Cross the DDIM source of texture and the source of target moments."""

import torch
from . import cifar_texture as rgb, mechanism as m, drift


def center(pack, t):
    return 0.5 * (pack[f"p{t}"] + pack[f"n{t}"])


def moments(pack, t):
    return m.target(pack[f"p{t}"], pack[f"n{t}"])


def cross(pack, texture, stats):
    return m.project(center(pack, texture), *moments(pack, stats))


def hybrid(pack, kind, width):
    """Split only the between-step change. Keep the final statistics unchanged."""
    early, late = center(pack, 1), center(pack, 20)
    delta = early - late
    smooth = drift.avg(delta, width)
    if kind == "high":
        ref = early - smooth
    elif kind == "low":
        ref = late + smooth
    elif kind == "chroma":
        ref = early - delta.mean(1, keepdim=True)
    elif kind == "gray":
        ref = late + delta.mean(1, keepdim=True)
    elif kind in ("disagree", "agree"):
        _, me = m.moments(late, width)
        _, odd = m.moments(0.5 * (pack["p20"] - pack["n20"]), width)
        gate = odd / (me + odd).clamp_min(1.0e-8)
        ref = late + delta * (gate if kind == "disagree" else 1 - gate)
    else:
        raise ValueError(kind)
    return m.project(ref, *moments(pack, 20))


def candidates(pack):
    for t in (1, 5, 10, 15, 20):
        yield f"t{t}", cross(pack, t, 20)
    for k in (3, 5, 9):
        for kind in ("high", "low", "agree", "disagree"):
            yield f"{kind}{k}", hybrid(pack, kind, k)
    for kind in ("gray", "chroma"):
        yield kind, hybrid(pack, kind, 5)
    early, late = center(pack, 1), center(pack, 20)
    mu, s = moments(pack, 20)
    for f in (0.25, 0.5, 0.75):
        yield f"blend{f}", m.project(torch.lerp(late, early, f), mu, s)
    for t in (1, 5, 10):
        for u in (1, 5, 10, 15):
            yield f"texture{t}_stats{u}", cross(pack, t, u)
    for k in (3, 7, 9):
        yield f"first_window{k}", m.project(early, *m.target(pack["p20"], pack["n20"], k), k)


def candidate(pack):
    """First texture, endpoint moments in a smaller neighborhood."""
    return m.project(center(pack, 1), *m.target(pack["p20"], pack["n20"], 3), 3)


def purify(pur, x, z=None, guided=True):
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or pur.noise_steps != 100:
        raise ValueError("Expected CIFAR RGB and 100 levels")
    z = torch.randn_like(x) if z is None else z
    if z.shape != x.shape:
        raise ValueError("Noise must match images")
    p, lp = rgb.trajectory(pur, x, z, guided, indices=(0,))
    n, ln = rgb.trajectory(pur, x, -z, guided, indices=(0,))
    return candidate(dict(p1=lp[0], n1=ln[0], p20=p, n20=n))


def parallel(change, pert):
    """Offline only. A zero input difference has no recoverable direction."""
    dims = (1, 2, 3)
    coef = (change * pert).sum(dims, keepdim=True) / pert.square().sum(dims, keepdim=True).clamp_min(
        1.0e-15
    )
    return coef * pert
