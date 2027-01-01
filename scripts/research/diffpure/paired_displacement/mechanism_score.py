"""Four frozen readers, observed and counterfactual quantities kept separate."""

import gzip, json
from mechanism_generate import (
    ds,
    m,
    drift,
    setup,
    torch,
    DOC,
    ROOT,
    SEEDS,
    BATCH,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
    token,
    readers,
)
from drift_score import measure
from advpur.research.diffpure.paired_displacement import mechanism_controls as c


def load(seed, device):
    folder = ROOT / str(seed)
    info = ds.cp.read(folder / "protocol.json")
    assert seed == info["seed"]

    def get(i):
        key = info["routes"][i]
        pack = ds.mp.cached(folder / f"{i}.pt", token(info, key))
        if ds.resources.tensor_digest([pack["raw"]]) != info["images"][key]:
            raise ValueError("Changed inputs")
        return {k: x.to(device) for k, x in pack.items()}

    return info, get


def check(device):
    info, get = load(SEEDS[0], device)
    _, pur, sha = setup(device)
    assert sha == info["network"]["direct75_120"]
    v = get(1)
    raw = v["raw"]
    z = ds.mp.field(raw, info["seed"], device).to(device)
    with torch.no_grad():
        x = raw[:BATCH]
        y = m.purify(pur, x, z[:BATCH])
        ref = c.views(v, info["schedule"][2])["candidate"][:BATCH]
        torch.testing.assert_close(y, ref, rtol=0, atol=2.0e-6)
        wide = drift.guided(pur, x, z[:BATCH], v["dp"][:BATCH])
        torch.testing.assert_close(wide, v["wide"][:BATCH], rtol=0, atol=1.0e-6)
    a = raw[:1].clone().requires_grad_()
    out = m.purify(pur, a, z[:1])
    grad = torch.autograd.grad(out.square().mean(), a)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    results = dict(batch=BATCH, max_abs=float((y - ref).abs().max()), gradient_norm=float(grad.norm()))
    print("smoke", results, flush=True)
    atomic_json(DOC / "smoke.json", results)


def lowpass(x, base):
    return 255 * m.rms(drift.avg(x, 9) - drift.avg(base, 9)).flatten()


@torch.no_grad()
def score(seed, device):
    info, get = load(seed, device)
    _, pur, sha = setup(device)
    assert sha == info["network"]["direct75_120"]
    nets = readers("mstar", info, device)
    results = {}
    for i, key in enumerate(info["routes"]):
        pack = get(i)
        if seed == SEEDS[0]:
            pack["b"] = torch.cat(
                [drift.probe(pur, x, torch.zeros_like(x)) for x in pack["raw"].split(BATCH)]
            )
        v = c.views(pack, info["schedule"][2])
        if i == 0:
            assert key == "clean"
            paired = v
            clean_pack = pack
        dirs = {}
        if i and seed == SEEDS[0]:
            original = c.directions(clean_pack)
            keep = (v["raw"] != paired["raw"]).flatten(1).any(1)
            for k, value in c.directions(pack).items():
                stats = c.metrics(value[keep], original[k][keep], v["raw"][keep], paired["raw"][keep])
                dirs[k] = {name: t.tolist() for name, t in stats.items()}
        rows = {}
        for name, x in v.items():
            if not (x.min() >= 0 and x.max() <= 1):
                raise ValueError(name)
            item = measure(x, paired[name], paired["raw"], v["wide"])
            item["lowpass"] = lowpass(x, paired["raw"]).tolist()
            item["local_std"] = (255 * m.moments(x)[1].sqrt().flatten(1).mean(1)).tolist()
            if "plain" in v:
                item["edit"] = (255 * m.rms(x - v["plain"]).flatten()).tolist()
            item["pred"] = {
                r: torch.cat([net(a).argmax(1) for a in x.split(BATCH)]).tolist()
                for r, net in nets.items()
            }
            rows[name] = item
        results[key] = dict(
            views=rows, directions=dirs, direction_ids=keep.nonzero().flatten().tolist() if dirs else []
        )
        reader = key.split("/")[0] if i else "resnet18"
        print(
            seed,
            key,
            {k: sum(a == b for a, b in zip(info["labels"], r["pred"][reader])) for k, r in rows.items()},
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
