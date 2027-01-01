"""Descriptive follow-up on the 160 chips not used for the spatial sweep."""

from mechanism_score import (
    ds,
    m,
    torch,
    SEEDS,
    BATCH,
    readers,
    load,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
)
from summarize import save, np, interval


@torch.no_grad()
def run(seed, device, rows, checks):
    info, get = load(seed, device)
    nets = readers("mstar", info, device)
    y = torch.tensor(info["labels"][40:], device=device)
    x = get(0)["raw"][40:]
    refs = {r: torch.cat([net(a).argmax(1) for a in x.split(BATCH)]) == y for r, net in nets.items()}
    by = {}
    for i, route in enumerate(info["routes"]):
        pack = {k: v[40:] for k, v in get(i).items()}
        a = pack["raw"]
        raw = ds.quality("mstar", a, x)
        variants = dict(
            raw=a,
            wide=pack["wide"],
            weak=(a + pack["dp"] + pack["dn"]).clamp(0, 1),
            bounded=m.bounded(pack),
            local_off=m.bounded(pack, detail=0),
            tight=m.bounded(pack, radius=8),
        )
        for reader in ([route.split("/")[0]] if i else list(nets)):
            source = torch.cat([nets[reader](u).argmax(1) for u in a.split(BATCH)]) == y
            bad = refs[reader] & ~source
            for name, b in variants.items():
                qual = ds.quality("mstar", b, x)
                ok = torch.cat([nets[reader](u).argmax(1) for u in b.split(BATCH)]) == y
                better = qual["rmse"] < raw["rmse"]
                all_four = (
                    better
                    & (qual["ssim"] > raw["ssim"])
                    & (qual["bright_iou"] > raw["bright_iou"])
                    & (qual["edge_cos"] > raw["edge_cos"])
                )
                if i:
                    by.setdefault(name, []).append(
                        dict(
                            acc=100.0 * ok,
                            rmse=qual["rmse"],
                            ssim=qual["ssim"],
                            bright_iou=qual["bright_iou"],
                            edge_cos=qual["edge_cos"],
                            joint=100.0 * (ok & bad & better),
                        )
                    )
                rows.append(
                    dict(
                        seed=seed,
                        route=route,
                        reader=reader,
                        method=name,
                        n=len(y),
                        correct=int(ok.sum()),
                        lost=int(bad.sum()),
                        recover=int((ok & bad).sum()),
                        joint=int((ok & bad & better).sum()),
                        joint4=int((ok & bad & all_four).sum()),
                        closer=int(better.sum()),
                        spoilt=int((~ok & source).sum()),
                        **{k: float(u.mean()) for k, u in qual.items()},
                    )
                )

    # The first four examples of each class were used to screen parameters.
    labels = y.cpu().numpy()
    rng = np.random.default_rng(20270101)
    w = np.zeros((5000, len(labels)), float)
    for label in range(10):
        ix = np.flatnonzero(labels == label)
        n = len(ix)
        w[:, ix] = rng.multinomial(n, [1 / n] * n, size=len(w))
    w /= len(labels)
    for ref in ("raw", "wide", "weak", "local_off", "tight"):
        for metric in by[ref][0]:

            def values(name):
                return np.stack([r[metric].cpu().numpy() for r in by[name]]).astype(float).mean(0)

            mean, lo, hi = interval(values("bounded") - values(ref), w)
            checks.append(dict(seed=seed, ref=ref, metric=metric, delta=mean, lo=lo, hi=hi))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    rows = []
    checks = []
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for seed in SEEDS:
            run(seed, ds.cp.only_device(), rows, checks)
    save("mechanism/bounded_ci", checks)
    save("mechanism/bounded", rows)
    sums = []
    for seed in SEEDS:
        for group in ("clean", "source"):
            for name in dict.fromkeys(r["method"] for r in rows):
                selected = [
                    r
                    for r in rows
                    if r["seed"] == seed
                    and r["method"] == name
                    and (r["route"] == "clean") == (group == "clean")
                ]
                sums.append(
                    dict(
                        seed=seed,
                        group=group,
                        method=name,
                        **{
                            k: (
                                float(np.mean([r[k] for r in selected]))
                                if k in ("rmse", "ssim", "edge_cos", "bright_iou")
                                else sum(r[k] for r in selected)
                            )
                            for k in list(rows[0])[4:]
                        },
                    )
                )
    save("mechanism/bounded_summary", sums)
