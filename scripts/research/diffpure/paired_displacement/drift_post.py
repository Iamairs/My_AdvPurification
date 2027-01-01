"""Post hoc check on the same chips. No model selection or additional training."""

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


def cancel(y, a, z):
    dims = (1, 2, 3)
    scale = ((y - a) * z).sum(dims, keepdim=True) / z.square().sum(dims, keepdim=True).clamp_min(1.0e-12)
    return (y - scale * z).clamp(0, 1)


def histogram(x, reference):
    """Diagnostic only. Preserve rank order, replace the empirical intensity distribution."""
    order = x.flatten(1).argsort(dim=1, stable=True)
    values = reference.flatten(1).sort(1).values
    return torch.zeros_like(values).scatter_(1, order, values).reshape_as(x)


@torch.no_grad()
def run(device):
    info, first = load(SEEDS[0], device)
    second, repeat = load(SEEDS[1], device)
    assert info["ids"] == second["ids"]
    nets = readers("mstar", info, device)
    y = torch.tensor(info["labels"], device=device)
    x = first(0)["raw"]
    fields = [ds.mp.field(x, s, device) for s in SEEDS]
    assert ds.resources.tensor_digest(fields) == info["fields"]
    z, w = [f.to(device) for f in fields]
    _, archive = read(DOC / f"{SEEDS[0]}.json.gz")
    rows = []
    values = {}
    for i, route in enumerate(second["routes"]):
        left, right = first(i), repeat(i)
        a = left["raw"]
        models = list(nets) if not i else [route.split("/")[0]]
        views = {}
        for name in ("wide", "min40"):
            v, u = left[name], right[name]
            views[name] = v
            views[name + "_mean"] = (v + u) * 0.5
            views[name + "_remove"] = cancel(v, a, z)
            views[name + "_placebo"] = cancel(v, a, w)
            removed = views[name + "_remove"]
            diff = v - removed
            moved = diff.roll((diff.size(2) // 2, diff.size(3) // 2), (2, 3))
            views[name + "_moved"] = (removed + moved).clamp(0, 1)
            views[name + "_remove_hist"] = histogram(removed, v)
            views[name + "_mean_hist"] = histogram(views[name + "_mean"], v)
        for k in ("weak", "min40", "raw"):
            views[k + "_to_wide"] = histogram(left[k], left["wide"])
        for method, b in views.items():
            qual = ds.quality("mstar", b, x)
            for reader in models:
                pred = torch.cat([nets[reader](img).argmax(1) for img in b.split(BATCH)])
                if method in ("wide", "min40"):
                    assert pred.tolist() == archive[route]["views"][method]["pred"][reader]
                metrics = dict(acc=100.0 * (pred == y), **qual)
                values.setdefault(("main" if i else "clean", method), []).append(
                    {k: t.cpu().numpy() for k, t in metrics.items()}
                )
                rows.append(
                    dict(
                        route=route,
                        reader=reader,
                        method=method,
                        correct=int((pred == y).sum()),
                        **{k: float(t.mean()) for k, t in qual.items()},
                    )
                )
    save("drift/post_detail", rows)
    result = []
    boot = weights(np.array(info["labels"]))
    for (group, method), metrics in values.items():
        avg = {k: np.stack([v[k] for v in metrics]).astype(float).mean(0) for k in metrics[0]}
        ref = np.stack([v["acc"] for v in values[group, "wide"]]).astype(float).mean(0)
        diff, lo, hi = interval(avg["acc"] - ref, boot)
        result.append(
            dict(
                group=group,
                method=method,
                n=len(metrics) * len(y),
                **{k: float(v.mean()) for k, v in avg.items()},
                vs_wide=diff,
                lo=lo,
                hi=hi,
            )
        )
    save("drift/post", result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
