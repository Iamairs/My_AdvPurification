"""RGB antithetic DDIM. Share paths between image-only reconstruction rules."""

import torch
from . import mechanism as m, drift


def grid(pur):
    if (
        pur.sampler != "ddim"
        or pur.steps != 20
        or not 20 <= pur.noise_steps <= 180
        or pur.sampling["ddim_eta"] != 0
    ):
        raise ValueError("Expected deterministic DDIM-20 at a supported VP level")
    return torch.linspace(0, pur.noise_steps - 1, 20).round().long().flip(0).tolist()


def trajectory(pur, x, z, guided, *, indices=(9,)):
    times = grid(pur)

    def sigma(t):
        a = float(pur.process.alphas_cumprod[t])
        return ((1 - a) / a) ** 0.5

    delta = drift.probe(pur, x, z) - x if guided else None
    clock = iter(times)
    snapshots = []
    keep = {times[i] for i in indices}

    def record(pred):
        t = next(clock)
        if delta is not None:
            pred = pred + 2 * (sigma(t) / sigma(times[0])) ** 0.5 * delta
        if t in keep:
            snapshots.append(((pred + 1) * 0.5).clamp(0, 1))
        return pred

    top = torch.full((len(x),), times[0], device=x.device, dtype=torch.long)
    state = pur.process.q_sample(2 * x - 1, top, noise=z)
    end = pur._reverse(state, denoised_fn=record)
    return ((end + 1) * 0.5).clamp(0, 1), snapshots


def paths(pur, x, z, guided=True):
    if x.ndim != 4 or x.size(1) != 3 or x.shape != z.shape:
        raise ValueError("Expected a matching field for each RGB image")
    p, mp = trajectory(pur, x, z, guided)
    n, mn = trajectory(pur, x, -z, guided)
    return p, n, (mp[0] + mn[0]) * 0.5


def combine(p, n, mid):
    avg = 0.5 * (p + n)
    mu, var = m.target(p, n)
    # Local moments at each channel, including only valid pixels near the edge.
    power = m.moments(avg)[1]
    lost = m.moments(0.5 * (p - n))[1]
    gain = (1 + lost / power.clamp_min(1.0e-8)).sqrt()
    return dict(
        single=p,
        negative=n,
        mean=avg,
        variance=(avg + (gain - 1) * (avg - mu)).clamp(0, 1),
        adaptive=m.shrink(p, n),
        middle=m.project(mid, mu, var),
    )


def purify(pur, x, method, z=None, guided=True):
    if method not in ("variance", "adaptive", "middle"):
        raise ValueError("Unknown RGB reconstruction")
    z = torch.randn_like(x) if z is None else z
    return combine(*paths(pur, x, z, guided))[method]
