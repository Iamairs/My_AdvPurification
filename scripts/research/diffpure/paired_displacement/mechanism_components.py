"""What part of a guided endpoint can a scalar times the original direction explain?"""

from mechanism_score import (
    ds,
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
from summarize import save, np
from mechanism_tables import weights, interval


def split(pack):
    y, d = pack["plain"], pack["dp"]
    delta = pack["wide"] - y
    dot = (delta * d).flatten(1).sum(1)
    gain = dot / d.flatten(1).square().sum(1).clamp_min(1.0e-12)
    projection = gain[:, None, None, None] * d
    residual = delta - projection
    share = projection.flatten(1).square().sum(1) / delta.flatten(1).square().sum(1).clamp_min(1.0e-12)
    return (
        dict(
            plain=y,
            wide=pack["wide"],
            parallel=(y + projection).clamp(0, 1),
            residual=(y + residual).clamp(0, 1),
        ),
        gain,
        share,
    )


@torch.no_grad()
def run(device):
    info, get = load(SEEDS[0], device)
    nets = readers("mstar", info, device)
    y = torch.tensor(info["labels"], device=device)
    boot, _ = weights(y.cpu().numpy())
    groups = {}
    rows = []
    for i, route in enumerate(info["routes"]):
        v, gain, share = split(get(i))
        if i == 0:
            clean = v
        for reader in ([route.split("/")[0]] if i else list(nets)):
            metrics = dict(gain=gain, parallel_energy=share)
            for name, b in v.items():
                pred = torch.cat([nets[reader](x).argmax(1) for x in b.split(BATCH)])
                metrics[name] = 100.0 * (pred == y)
                metrics[name + "_response"] = 255 * (b - clean[name]).flatten(1).square().mean(1).sqrt()
            values = {k: t.cpu().numpy().astype(float) for k, t in metrics.items()}
            rows.append(
                dict(group=route, reader=reader, **{k: float(u.mean()) for k, u in values.items()})
            )
            groups.setdefault("source" if i else "clean_all", []).append(values)
    checks = []
    for key, vals in groups.items():
        avg = {k: np.stack([v[k] for v in vals]).mean(0) for k in vals[0]}
        rows.append(dict(group=key, reader="all", **{k: float(u.mean()) for k, u in avg.items()}))
        for k in ("plain", "parallel", "residual"):
            mean, lo, hi = interval(avg["wide"] - avg[k], boot)
            checks.append(dict(group=key, ref=k, delta=mean, lo=lo, hi=hi))
    save("mechanism/components", rows)
    save("mechanism/component_ci", checks)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
