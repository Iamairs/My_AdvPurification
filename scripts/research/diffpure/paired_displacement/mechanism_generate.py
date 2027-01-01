"""Prespecified screening and repeat on the same chips with fresh fields."""

from observe import (
    ds,
    model,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
    json_hash,
)
from drift_dev import setup
from score import readers
from advpur.research.diffpure.paired_displacement import mechanism as m, drift
import time, hashlib

DOC = ds.DOC / "mechanism"
ROOT = ds.TEMP / "mechanism_v1"
SEEDS = (185010, 195010)
BATCH = 40


def cohort(cfg, device):
    old = ds.cp.read(ds.DOC / "drift/155010.json")
    blocked = old["inputs"]["excluded"] + old["ids"]
    assert len(set(blocked)) == 1400
    test, ar, _ = ds.mp.cohort(cfg)
    left = set(ar.ids[i] for i in ar.evaluation) - set(blocked)
    assert len(left) == 525
    ordered = sorted(left, key=lambda s: hashlib.sha256(("paired-mechanism/v1/" + s).encode()).digest())
    groups = [[s for s in ordered if ar.labels[ar.index[s]] == k] for k in range(10)]
    ids = [g[i] for i in range(30) for g in groups if i < len(g)][:200]
    assert len(set(ids)) == 200 and set(ids).isdisjoint(blocked)
    idx = [ar.index[k] for k in ids]
    labels = torch.as_tensor(ar.labels[idx], dtype=torch.long)
    part = ds.resources.Chips(torch.from_numpy(ar.clean[idx]), labels, ids, test.fingerprint)
    inputs = dict(
        dataset=ds.resources.VERSION,
        manifest=ds.resources.MANIFEST,
        excluded=blocked,
        readers=old["inputs"]["readers"],
        attacks={},
    )
    nets = readers("mstar", dict(inputs=inputs, network=old["network"]), device)
    data = {"clean": part.clean}
    for src in ("resnet18", "vit_tiny_patch16"):
        for attack in ds.cp.PRIMARY:
            x, pred, meta = ds.mp.fetch(ar, part, src, attack, inputs["readers"][src])
            got = torch.cat([nets[src](a.to(device)).argmax(1).cpu() for a in x.split(BATCH)])
            if not torch.equal(got, pred):
                raise ValueError(f"{src}/{attack} prediction mismatch")
            key = src + "/" + attack
            data[key] = x
            inputs["attacks"][key] = meta
    print("verified", torch.bincount(labels).tolist(), flush=True)
    return part, data, inputs


def token(info, key):
    return dict(identity=json_hash(info), key=key)


def batch(pur, shared, a, z, full):
    v = m.paired(pur, a, z, (119, 100, 63))
    if full:
        d = v["dp"]
        stable = (d + v["dn"]) * 0.5
        odd = d - stable
        moved = stable.roll((a.size(-2) // 2, a.size(-1) // 2), (2, 3))
        v["shared_d"] = drift.probe(shared, a, z) - a
        v["plain"] = model.trace(pur, a, z)[1]
        v["shifted"] = drift.guided(pur, a, z, m.match(moved + odd, d))
        v["even"] = drift.guided(pur, a, z, m.match(stable, d))
        v["entry"] = model.trace(pur, (a + m.schedule(pur)[2] * d).clamp(0, 1), z)[1]
    return {k: x.cpu() for k, x in v.items()}


@torch.no_grad()
def run(device):
    cfg, pur, sha = setup(device)
    part, data, inputs = cohort(cfg, device)
    _, make, _, net = ds.prepare("mstar", device)
    shared = make(120)
    for j, seed in enumerate(SEEDS):
        z = ds.mp.field(part.clean, seed, device)
        folder = ROOT / str(seed)
        info = dict(
            batch=BATCH,
            seed=seed,
            network=dict(direct75_120=sha, shared=net["weights"], reader=net["reader"]),
            inputs=inputs,
            ids=part.ids,
            labels=part.labels.tolist(),
            routes=list(data),
            schedule=m.schedule(pur),
            fields=ds.resources.tensor_digest([z]),
            images={k: ds.resources.tensor_digest([x]) for k, x in data.items()},
        )
        atomic_json(folder / "protocol.json", info)
        for i, key in enumerate(info["routes"]):
            path = folder / f"{i}.pt"
            stamp = token(info, key)
            if path.with_suffix(".json").exists():
                ds.mp.cached(path, stamp)
                continue
            start = time.monotonic()
            batches = [
                batch(pur, shared, a.to(device), b.to(device), j == 0)
                for a, b in zip(data[key].split(BATCH), z.split(BATCH), strict=True)
            ]
            ds.mp.stamped_save(path, {k: torch.cat([v[k] for v in batches]) for k in batches[0]}, stamp)
            print(
                seed,
                key,
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
