"""Paired low-noise directions and local texture constraints, linear MSTAR."""

import torch
from . import drift


def rms(x):
    return x.square().mean((1, 2, 3), keepdim=True).clamp_min(1.0e-16).sqrt()


def match(x, like):
    return x * (rms(like) / rms(x))


def schedule(pur):
    if (
        pur.steps != 20
        or pur.noise_steps != 120
        or pur.sampler != "ddim"
        or pur.sampling["ddim_eta"] != 0
    ):
        raise ValueError("Expected 120/20 deterministic DDIM")
    times = torch.linspace(0, 119, 20).round().long().flip(0).tolist()
    s = [
        ((1 - float(pur.process.alphas_cumprod[t])) / float(pur.process.alphas_cumprod[t])) ** 0.5
        for t in times
    ]
    gain = [(v / s[0]) ** 0.5 for v in s]
    mass = sum(g * (1 - b / a) for g, a, b in zip(gain, s, s[1:] + [0.0]))
    return times, gain, mass


def path(pur, a, z, d, snapshots=()):
    times, gain, _ = schedule(pur)
    it = iter(zip(times, gain))
    states = {}

    def step(v):
        t, g = next(it)
        adjusted = v + 2 * g * d
        if t in snapshots:
            states[t] = ((adjusted + 1) * 0.5).clamp(0, 1)
        return adjusted

    top = torch.full((len(a),), 119, dtype=torch.long, device=a.device)
    y = pur.process.q_sample(a * 2 - 1, top, noise=z)
    return ((pur._reverse(y, denoised_fn=step) + 1) * 0.5).clamp(0, 1), states


def paired(pur, a, z, times=(63,)):
    dp = drift.probe(pur, a, z) - a
    dn = drift.probe(pur, a, -z) - a
    p, left = path(pur, a, z, dp, times)
    n, right = path(pur, a, -z, dn, times)
    return dict(
        raw=a, dp=dp, dn=dn, wide=p, other=n, **{f"t{t}": (left[t] + right[t]) * 0.5 for t in times}
    )


def moments(x, k=5):
    m = drift.avg(x, k)
    return m, (drift.avg(x.square(), k) - m.square()).clamp_min(0.0)


def project(x, mu, var, k=5):
    m, s = moments(x, k)
    g = (var.clamp_min(1.0e-8) / s.clamp_min(1.0e-8)).sqrt()
    return (mu + torch.where((var > 1.0e-8) & (s > 1.0e-8), g * (x - m), 0.0)).clamp(0, 1)


def target(p, n, k=5):
    mu, v = moments(0.5 * (p + n), k)
    return mu, v + moments(0.5 * (p - n), k)[1]


def restore(pack, t=63, k=5):
    return project(pack[f"t{t}"], *target(pack["wide"], pack["other"], k), k)


def closest(x, mu, v, k=5):
    # Average the overlapping window projections including all centers that contain a pixel.
    m, s = moments(x, k)
    g = (v.clamp_min(1.0e-8) / s.clamp_min(1.0e-8)).sqrt()
    g = torch.where((v > 1.0e-8) & (s > 1.0e-8), g, 0.0)
    return (drift.avg(mu - g * m, k) + drift.avg(g, k) * x).clamp(0, 1)


def purify(pur, x, z=None):
    """One frozen U-Net, paired full paths, first estimate as texture reference."""
    if x.ndim != 4 or x.size(1) != 1:
        raise ValueError("Expected NCHW linear MSTAR")
    if z is None:
        z = torch.randn_like(x)
    if z.shape != x.shape:
        raise ValueError("One random field per image required")
    pair = paired(pur, x, z, (119,))
    return closest(pair["t119"], *target(pair["wide"], pair["other"]))


def bounded(pack, gain=3, radius=12, detail=2):
    """Exploratory amplitude-limited output using the stable probe and local residual."""
    a = pack["raw"]
    d = (gain * 0.5) * (pack["dp"] + pack["dn"])
    limit = radius / 255
    anchor = (a + d.clamp(-limit, limit)).clamp(0, 1)
    spatial = drift.avg(0.5 * (pack["wide"] + pack["other"]) - anchor, 9)
    correction = d + spatial * (detail / 255) / rms(spatial)
    return (a + correction.clamp(-limit, limit)).clamp(0, 1)


def shrink(p, n):
    # Local-reliability comparison at 9234d1c, 5x5, "negative".
    avg, half = (p + n) * 0.5, (p - n) * 0.5
    v, h = moments(avg)[1], moments(half)[1]
    proposal = avg + ((h - v).relu() / (v + h).clamp_min(1.0e-8)) * half
    mu, s = moments(proposal)
    return (mu + ((v + h + 1.0e-8) / (s + 1.0e-8)).sqrt() * (proposal - mu)).clamp(0, 1)


def reconstruct(pur, x, z=None, method="end_one"):
    """Main baselines and follow-up. Supply the same field for comparisons."""
    if method not in ("end_one", "shrink", "bounded", "candidate"):
        raise ValueError("Unknown reconstruction")
    if x.ndim != 4 or x.size(1) != 1:
        raise ValueError("Expected NCHW linear MSTAR")
    if z is None:
        z = torch.randn_like(x)
    if z.shape != x.shape:
        raise ValueError("One random field per image required")
    if method == "candidate":
        return purify(pur, x, z)
    if method == "end_one":
        from .model import trace

        schedule(pur)
        d = drift.probe(pur, x, z) - x
        return (trace(pur, x, z)[1] + d).clamp(0, 1)
    pack = paired(pur, x, z, ())
    if method == "bounded":
        return bounded(pack)
    return shrink(pack["wide"], pack["other"])
