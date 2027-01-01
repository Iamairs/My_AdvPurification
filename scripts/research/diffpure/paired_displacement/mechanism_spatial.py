"""Exploratory spatial comparisons on 40 previously scored chips."""

from mechanism_quota import (
    run,
    ds,
    m,
    drift,
    torch,
    SEEDS,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
)


def proposals(pack, z):
    a = pack["raw"]
    p, n = pack["wide"], pack["other"]
    avg = (p + n) * 0.5
    e = (pack["dp"] + pack["dn"]) * 0.5
    weak = (a + 2 * e).clamp(0, 1)
    for k in (3, 5, 9, 15):
        mu, var = m.target(p, n, k)
        obs, s = m.moments(weak, k)
        dark = 1 / (1 + (mu * 255 / 15) ** 2)
        for tag, d in dict(
            base=mu - obs,
            relative=(mu - obs) * dark,
            light=(mu - obs) * (1 - dark),
            texture=(p - weak) * dark,
            noise=(p - n) * dark,
            gauss=z * dark,
            original=e * dark,
            scale=(mu - obs) * (weak / (obs + 1 / 255)),
            signed=(mu - obs).tanh().sign(),
        ).items():
            for dose in (2, 3, 4):
                step = d * (dose / 255) / m.rms(d)
                yield f"{tag}_{k}_{dose}", (weak + step).clamp(0, 1)
        for clip in (3, 5, 8):
            yield f"clip_{k}_{clip}", (weak + (mu - obs).clamp(-clip / 255, clip / 255)).clamp(0, 1)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device(), proposals, "spatial_pilot")
