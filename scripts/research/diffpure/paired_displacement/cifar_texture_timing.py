"""Secondary analysis: keep the endpoint statistics fixed and vary reference only."""

from cifar_texture_run import (
    ds,
    rgb,
    m,
    DOC,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    BATCH,
)
from summarize import read, save, interval, weights, np


@torch.no_grad()
def run(device):
    cfg, make, net, meta = ds.prepare("cifar10", device)
    info, pack = read(DOC / "main.json.gz")
    assert meta == info["network"]
    part, data, _ = ds.take_cifar(cfg, net, device, 0)
    z = ds.mp.field(part.clean, info["seed"], device)
    pur = make(info["level"])
    ix = (0, 4, 9, 14, 19)
    y = part.labels.numpy()
    w = weights(y)
    rows = []
    values = {}
    for route, x in data.items():
        batches = []
        for a, b in zip(x.split(BATCH), z.split(BATCH), strict=True):
            a, b = a.to(device), b.to(device)
            p, lp = rgb.trajectory(pur, a, b, True, indices=ix)
            n, ln = rgb.trajectory(pur, a, -b, True, indices=ix)
            stats = m.target(p, n)
            refs = {f"step{i+1}": (u + v) / 2 for i, u, v in zip(ix, lp, ln, strict=True)}
            refs["shift"] = refs["step10"].roll((16, 16), (2, 3))
            refs["input"] = a
            batches.append({k: m.project(ref, *stats) for k, ref in refs.items()})
        for name in batches[0]:
            out = torch.cat([v[name] for v in batches])
            pred = torch.cat([net(u).argmax(1) for u in out.split(BATCH)]).cpu().numpy()
            qual = ds.quality("cifar10", out, part.clean.to(device))
            if name == "step10":
                ref = pack[route]["views"]["middle"]
                assert pred.tolist() == ref["pred"]
                np.testing.assert_allclose(qual["rmse"].cpu().numpy(), ref["rmse"], rtol=0, atol=1.0e-5)
            metrics = dict(acc=100.0 * (pred == y), **{k: t.cpu().numpy() for k, t in qual.items()})
            if route != "clean":
                values.setdefault(name, []).append(metrics)
            rows.append(
                dict(
                    route=route,
                    method=name,
                    correct=int((pred == y).sum()),
                    **{k: float(v.mean()) for k, v in metrics.items()},
                )
            )
        print("replayed", route, flush=True)
    save("cifar_texture/timing_detail", rows)
    summary = []
    for name, group in values.items():
        for metric in group[0]:

            def avg(key):
                return np.stack([r[metric] for r in values[key]]).astype(float).mean(0)

            a = avg(name)
            diff, lo, hi = interval(avg("step10") - a, w)
            summary.append(
                dict(
                    method=name, metric=metric, mean=float(a.mean()), middle_minus_ref=diff, lo=lo, hi=hi
                )
            )
    save("cifar_texture/timing", summary)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
