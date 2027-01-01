"""Exploratory bound comparisons on 40 previously scored chips."""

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
    avg = (pack["wide"] + pack["other"]) * 0.5
    e = (pack["dp"] + pack["dn"]) * 0.5
    for gain in (2, 3, 4, 5):
        d = gain * e
        for radius in (6, 8, 12):
            b = radius / 255
            weak = (a + d.clamp(-b, b)).clamp(0, 1)
            yield f"weak_{gain}_{radius}", weak
            for k in (5, 9):
                move = drift.avg(avg - weak, k)
                for dose in (2, 3.5):
                    delta = move * (dose / 255) / m.rms(move)
                    yield f"step_{gain}_{radius}_{k}_{dose}", (a + (d + delta).clamp(-b, b)).clamp(0, 1)
                    yield f"proj_{gain}_{radius}_{k}_{dose}", (a + (weak + delta - a).clamp(-b, b)).clamp(
                        0, 1
                    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device(), proposals, "bound_pilot")
