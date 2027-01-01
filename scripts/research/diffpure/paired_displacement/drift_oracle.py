"""Offline counterfactuals using clean targets. Never use as a defense."""

from drift_score import (
    load,
    SEEDS,
    DOC,
    ds,
    torch,
    readers,
    BATCH,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
)
from summarize import np, save, read, weights, interval


@torch.no_grad()
def run(seed, device, rows, summary):
    info, get = load(seed, device)
    nets = readers("mstar", info, device)
    y = torch.tensor(info["labels"], device=device)
    clean = get(0)
    _, archive = read(DOC / f"{seed}.json.gz")
    stats = {}
    for i, route in enumerate(info["routes"][1:7], 1):
        reader = route.split("/")[0]
        v = get(i)
        for base in ("wide", "min40", "raw"):
            for effect in ("wide", "min40", "raw", "weak"):
                u = clean[base] + (v[effect] - clean[effect])
                x = u.clamp(0, 1)
                pred = torch.cat([nets[reader](img).argmax(1) for img in x.split(BATCH)])
                if base == effect:
                    assert pred.tolist() == archive[route]["views"][base]["pred"][reader]
                metrics = dict(
                    acc=100.0 * (pred == y),
                    rmse=255 * (x - clean["raw"]).flatten(1).square().mean(1).sqrt(),
                    clipped=100 * (x != u).float().flatten(1).mean(1),
                )
                stats.setdefault((base, effect), []).append(
                    {k: t.cpu().numpy() for k, t in metrics.items()}
                )
                rows.append(
                    dict(
                        seed=seed,
                        route=route,
                        base=base,
                        response=effect,
                        correct=int((pred == y).sum()),
                        **{k: float(t.mean()) for k, t in metrics.items()},
                    )
                )
    w = weights(np.array(info["labels"]))

    def avg(key, m):
        return np.stack([r[m] for r in stats[key]]).astype(float).mean(0)

    ref = avg(("wide", "wide"), "acc")
    for base, effect in stats:
        key = base, effect
        acc = avg(key, "acc")
        diff, lo, hi = interval(acc - ref, w)
        summary.append(
            dict(
                seed=seed,
                base=base,
                response=effect,
                correct=round(float(acc.mean()) * 12),
                acc=float(acc.mean()),
                rmse=float(avg(key, "rmse").mean()),
                clipped=float(avg(key, "clipped").mean()),
                vs_wide=diff,
                lo=lo,
                hi=hi,
            )
        )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    rows, summary = [], []
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for seed in SEEDS:
            run(seed, ds.cp.only_device(), rows, summary)
    save("drift/oracle_detail", rows)
    save("drift/oracle", summary)
