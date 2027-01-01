"""Generate paired DDIM endpoints once. Consume only verified fixed observations."""

from drift_dev import setup
from advpur.research.diffpure.paired_displacement import drift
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
from score import readers
import time

ROOT = ds.TEMP / "drift_v1"
SEEDS = (155010, 165010)
BATCH = 40


def cohort(cfg, device):
    old = ds.cp.read(ds.DOC / "results/mstar2_180.json")
    blocked = old["inputs"]["excluded"] + old["ids"]
    test, archive, _ = ds.mp.cohort(cfg)
    ids = ds.mp.select(archive.ids, archive.labels, list(map(int, archive.evaluation)), blocked)
    assert len(set(blocked)) == 1200 and len(set(blocked + ids)) == 1400
    idx = [archive.index[k] for k in ids]
    labels = torch.as_tensor(archive.labels[idx], dtype=torch.long)
    part = ds.resources.Chips(torch.from_numpy(archive.clean[idx]), labels, ids, test.fingerprint)
    inputs = dict(
        dataset=ds.resources.VERSION,
        manifest=ds.resources.MANIFEST,
        excluded=blocked,
        readers=old["inputs"]["readers"],
        attacks={},
    )
    nets = readers("mstar", dict(inputs=inputs, network=old["network"]), device)
    data = {"clean": part.clean}
    for src in ("resnet18", "vit_tiny_patch16", *ds.mp.READERS[1:-1]):
        for attack in (ds.cp.PRIMARY if src in ("resnet18", "vit_tiny_patch16") else ds.cp.PRIMARY[:1]):
            x, pred, meta = ds.mp.fetch(archive, part, src, attack, inputs["readers"][src])
            got = torch.cat([nets[src](a.to(device)).argmax(1).cpu() for a in x.split(BATCH)])
            if not torch.equal(got, pred):
                raise ValueError(f"{src}/{attack} prediction mismatch {(got!=pred).sum()}")
            key = src + "/" + attack
            data[key] = x
            inputs["attacks"][key] = meta
            print("verified", key, flush=True)
    assert len(data) == 9
    return part, data, inputs


def token(info, key):
    return dict(identity=json_hash(info), key=key)


def run_batch(a, z, w, pur, short, shared, full):
    out = dict(raw=a, b=drift.probe(pur, a, 0 * z))
    d = drift.probe(pur, a, z) - a
    out["wide"] = drift.guided(pur, a, z, d)
    if full:
        out["plain"] = model.trace(pur, a, z)[1]
        out["short"] = drift.guided(short, a, z, d)
        p = model.trace(shared, a, z)[1]
        q = model.trace(shared, a, w)[1]
        out["shared"] = p
        out["paired"] = model.corrected(a, p, q, 0.18)
    return {k: v.cpu() for k, v in out.items()}


@torch.no_grad()
def run(device):
    cfg, pur, sha = setup(device)
    part, data, inputs = cohort(cfg, device)
    short = ds.readout.sampler(pur.model, pur.process, cfg, 80)
    _, make, _, net = ds.prepare("mstar", device)
    shared = make(180)
    z, w = [ds.mp.field(part.clean, s, device) for s in SEEDS]
    for j, (noise, other) in enumerate(((z, w), (w, z))):
        folder = ROOT / str(SEEDS[j])
        routes = list(data)[: 7 if j else 9]
        info = dict(
            batch=BATCH,
            seed=SEEDS[j],
            second=None if j else SEEDS[1],
            network=dict(direct75_120=sha, shared=net["weights"], reader=net["reader"]),
            inputs=inputs,
            ids=part.ids,
            labels=part.labels.tolist(),
            routes=routes,
            fields=ds.resources.tensor_digest([noise, other]),
            images={k: ds.resources.tensor_digest([data[k]]) for k in routes},
        )
        atomic_json(folder / "protocol.json", info)
        for i, key in enumerate(routes):
            path = folder / f"{i}.pt"
            stamp = token(info, key)
            if path.with_suffix(".json").exists():
                ds.mp.cached(path, stamp)
                continue
            start = time.monotonic()
            batches = [
                run_batch(a.to(device), b.to(device), c.to(device), pur, short, shared, j == 0)
                for a, b, c in zip(
                    data[key].split(BATCH), noise.split(BATCH), other.split(BATCH), strict=True
                )
            ]
            ds.mp.stamped_save(path, {k: torch.cat([v[k] for v in batches]) for k in batches[0]}, stamp)
            print(
                SEEDS[j],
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
