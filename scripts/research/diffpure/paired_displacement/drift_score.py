"""Evaluate without invoking any classifier inside the reconstruction."""

import gzip, json
from drift_generate import ROOT, SEEDS, BATCH, token
from drift_dev import setup
from advpur.research.diffpure.paired_displacement import drift
from observe import (
    ds,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from score import readers
from advpur.research.diffpure.paired_displacement.drift_controls import variants, norm

DOC = ds.DOC / "drift"


def load(seed, device):
    folder = ROOT / str(seed)
    info = ds.cp.read(folder / "protocol.json")
    assert info["seed"] == seed

    def get(i):
        key = info["routes"][i]
        pack = ds.mp.cached(folder / f"{i}.pt", token(info, key))
        if ds.resources.tensor_digest([pack["raw"]]) != info["images"][key]:
            raise ValueError("Changed inputs")
        return variants({k: x.to(device) for k, x in pack.items()}, seed == SEEDS[0])

    return info, get


def check(device):
    info, get = load(SEEDS[0], device)
    _, pur, sha = setup(device)
    assert sha == info["network"]["direct75_120"]
    views = get(1)
    raw = views["raw"]
    z = ds.mp.field(raw, info["seed"], device).to(device)
    with torch.no_grad():
        y = drift.purify(pur, raw[:BATCH], z[:BATCH])
        ref = views["min40"][:BATCH]
        torch.testing.assert_close(y, ref, rtol=0, atol=1.0e-6)
    a = raw[:1].clone().requires_grad_()
    out = drift.purify(pur, a, z[:1])
    grad = torch.autograd.grad(out.square().mean(), a)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    results = dict(batch=BATCH, max_abs=float((y - ref).abs().max()), gradient_norm=float(grad.norm()))
    print("smoke", results, flush=True)
    atomic_json(DOC / "smoke.json", results)


def measure(v, paired, base, wide):
    d = 255 * (paired - base)
    r = 255 * (v - paired)
    e = 255 * (v - base)
    bright = ds.image_measures.bright(base)
    sq = e.flatten(1).square()
    top = (sq * bright).sum(1) / bright.sum(1)
    rest = (sq * (~bright)).sum(1) / (~bright).sum(1)

    def mean(z):
        return z.flatten(1).mean(1)

    tools = ds.quality("mstar", v, base)
    tools.update(
        d2=mean(d * d),
        r2=mean(r * r),
        cross=2 * mean(d * r),
        top=top,
        rest=rest,
        pull=255 * norm(v - wide).flatten(),
    )
    torch.testing.assert_close(
        tools["d2"] + tools["r2"] + tools["cross"], mean(e * e), rtol=2e-5, atol=1e-4
    )
    return {k: x.tolist() for k, x in tools.items()}


@torch.no_grad()
def score(seed, device):
    info, get = load(seed, device)
    nets = readers("mstar", info, device)
    results = {}
    for i, key in enumerate(info["routes"]):
        v = get(i)
        if i == 0:
            assert key == "clean"
            paired = v
        rows = {}
        for name, x in v.items():
            if not (x.min() >= 0 and x.max() <= 1):
                raise ValueError(name)
            item = measure(x, paired[name], paired["raw"], v["wide"])
            item["pred"] = {
                r: torch.cat([net(a).argmax(1) for a in x.split(BATCH)]).tolist()
                for r, net in nets.items()
            }
            rows[name] = item
        results[key] = dict(views=rows)
        reader = key.split("/")[0] if i else "resnet18"
        print(
            seed,
            key,
            {
                m: sum(a == b for a, b in zip(info["labels"], row["pred"][reader]))
                for m, row in rows.items()
            },
            flush=True,
        )
    atomic_json(DOC / f"{seed}.json", info)
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (DOC / f"{seed}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        device = ds.cp.only_device()
        check(device)
        for seed in SEEDS:
            score(seed, device)
