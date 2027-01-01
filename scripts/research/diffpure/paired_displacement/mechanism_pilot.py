"""Exploration only, first 40 of the previously evaluated seventh cohort."""

from observe import (
    ds,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from drift_dev import setup
from drift_generate import cohort
from score import readers
from summarize import save
from advpur.research.diffpure.paired_displacement import mechanism as m, drift

DOC = ds.DOC / "mechanism"
SEED = 175010


def variants(v):
    a, p, n = v["raw"], v["wide"], v["other"]
    avg = (p + n) * 0.5
    e = (v["dp"] + v["dn"]) * 0.5
    yield "raw", a
    yield "wide", p
    yield "mean", avg
    yield "even2", (a + 2 * e).clamp(0, 1)
    for k in (3, 5, 9):
        mu, var = m.target(p, n, k)
        for name, ref in dict(
            input=a, even2=a + 2 * e, end=avg, **{t: u for t, u in v.items() if t.startswith("t")}
        ).items():
            yield f"{name}_{k}", m.project(ref, mu, var, k)
            if k == 5:
                yield f"overlap_{name}", m.closest(ref, mu, var, k)
        ref = v["t63"]
        for frac in (0.25, 0.5, 0.75):
            yield f"blend{k}_{frac}", m.project(torch.lerp(ref, a + 2 * e, frac), mu, var, k)
        for j in (1, 2, 3):
            ref = m.closest(ref, mu, var, k)
            yield f"iter{k}_{j}", m.project(ref, mu, var, k)


@torch.no_grad()
def run(device):
    cfg, pur, sha = setup(device)
    part, data, info = cohort(cfg, device)
    nets = readers("mstar", dict(inputs=info, network=dict(reader=ds.resources.READER)), device)
    y = part.labels[:40].to(device)
    x = part.clean[:40].to(device)
    z = ds.mp.field(x, SEED, device).to(device)
    times = m.schedule(pur)[0][::3]
    assert 63 in times
    print(m.schedule(pur), flush=True)
    rows = []
    for key in [
        "clean",
        "resnet18/pgd_8_255",
        "vit_tiny_patch16/pgd_8_255",
        "vit_tiny_patch16/fgsm_8_255",
    ]:
        a = data[key][:40].to(device)
        v = m.paired(pur, a, z, times)
        for name, b in variants(v):
            qual = ds.quality("mstar", b, x)
            rows.append(
                dict(
                    route=key,
                    method=name,
                    res=int((nets["resnet18"](b).argmax(1) == y).sum()),
                    vit=int((nets["vit_tiny_patch16"](b).argmax(1) == y).sum()),
                    **{k: float(u.mean()) for k, u in qual.items()},
                )
            )
        print(key, flush=True)
    save("mechanism/pilot", rows)
    atomic_json(DOC / "pilot.json", dict(seed=SEED, ids=part.ids[:40], sha=sha, times=times))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEED)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
