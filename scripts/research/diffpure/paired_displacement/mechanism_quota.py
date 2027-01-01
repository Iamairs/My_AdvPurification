"""Post hoc fidelity experiment on previously sampled pairs."""

from mechanism_score import (
    ds,
    m,
    drift,
    torch,
    SEEDS,
    readers,
    load,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
)
from summarize import save


def proposals(pack, z):
    a = pack["raw"]
    p, n = pack["wide"], pack["other"]
    avg = (p + n) * 0.5
    noise = (p - n) * 0.5
    e = (pack["dp"] + pack["dn"]) * 0.5
    weak = (a + 2 * e).clamp(0, 1)
    yield "weak", weak
    for k in (3, 5, 9):
        mu, var = m.target(p, n, k)
        obs, s = m.moments(weak, k)
        hv = m.moments(noise, k)[1]
        gap = (var - s).relu()
        # A local quota for the variance that was lost to the low-noise correction.
        fraction = (gap / hv.clamp_min(1.0e-8)).clamp(0.0, 1.0).sqrt()
        for mode, delta in dict(
            noise=fraction * noise,
            gaussian=gap.sqrt() * z,
            contrast=m.project(weak, obs, var, k) - weak,
            both=torch.lerp(weak, avg, 0.25) - weak + fraction * noise,
        ).items():
            for dose in (2, 3.5, 5):
                step = delta * (dose / 255) / m.rms(delta)
                yield f"{mode}_{k}_{dose}", (weak + step).clamp(0, 1)
        if k == 5:
            for name, signal in dict(
                odd=(pack["dp"] - pack["dn"]) * 0.5,
                half=noise,
                gauss=z,
                end=p - weak,
                spatial=mu - obs,
                ref=m.restore(pack) - weak,
            ).items():
                for dose in (2, 3.5, 5):
                    yield f"{name}_fixed_{dose}", (weak + signal * (dose / 255) / m.rms(signal)).clamp(
                        0, 1
                    )
            for dose in (4, 6, 8):
                yield f"bound_{dose}", (weak + (p - weak).clamp(-dose / 255, dose / 255)).clamp(0, 1)
        yield f"budget_{k}", (weak + fraction * noise).clamp(0, 1)


@torch.no_grad()
def run(device, propose=proposals, table="quota_pilot"):
    info, get = load(SEEDS[0], device)
    nets = readers("mstar", info, device)
    y = torch.tensor(info["labels"][:40], device=device)
    x = get(0)["raw"]
    z = ds.mp.field(x, SEEDS[0], device)[:40].to(device)
    rows = []
    for i, route in enumerate(info["routes"]):
        pack = {k: v[:40] for k, v in get(i).items()}
        reader = route.split("/")[0] if i else "resnet18"
        for name, b in propose(pack, z):
            correct = int((nets[reader](b).argmax(1) == y).sum())
            qual = ds.quality("mstar", b, x[:40])
            rows.append(
                dict(
                    route=route,
                    method=name,
                    correct=correct,
                    **{k: float(u.mean()) for k, u in qual.items()},
                )
            )
    save("mechanism/" + table, rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
