"""Store the same intermediate clean estimates for all paired interventions."""

from cifar_texture_run import (
    ds,
    rgb,
    m,
    DOC as PARENT,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    BATCH,
    atomic_json,
)
from observe import json_hash
import time, sys

DOC = PARENT / "transfer"
ROOT = ds.TEMP / "rgb_transfer_v1"
CASES = {
    "dev": (0, 101010, True),
    "hold": (800, 201010, True),
    "repeat": (800, 206010, True),
    "plain": (800, 201010, False),
}
STEPS = (1, 5, 10, 15, 20)


def batch(pur, a, z, guided):
    idx = tuple(t - 1 for t in STEPS)
    p, left = rgb.trajectory(pur, a, z, guided, indices=idx)
    n, right = rgb.trajectory(pur, a, -z, guided, indices=idx)
    out = {"raw": a}
    for t, b, c in zip(STEPS, left, right, strict=True):
        out[f"p{t}"] = b
        out[f"n{t}"] = c
    assert torch.equal(out["p20"], p) and torch.equal(out["n20"], n)
    return {k: x.cpu() for k, x in out.items()}


def load(case, device):
    folder = ROOT / case
    info = ds.cp.read(folder / "protocol.json")
    assert info["case"] == case

    def get(i):
        key = info["routes"][i]
        pack = ds.mp.cached(folder / f"{i}.pt", dict(identity=json_hash(info), key=key))
        if ds.resources.tensor_digest([pack["raw"]]) != info["images"][key]:
            raise ValueError("Unexpected input")
        return {k: a.to(device) for k, a in pack.items()}

    return info, get


@torch.no_grad()
def run(device, cases, *, specs=CASES, level=100):
    cfg, make, net, meta = ds.prepare("cifar10", device)
    old = ds.cp.read(PARENT / "main.json")
    assert meta == old["network"]
    pur = make(level)
    for case in cases:
        offset, seed, guided = specs[case]
        part, data, inputs = ds.take_cifar(cfg, net, device, offset)
        assert len(set(part.digests)) == 200 and len(set(part.ids)) == 200
        assert set(part.ids).isdisjoint(inputs.get("excluded", []))
        z = ds.mp.field(part.clean, seed, device)
        info = dict(
            case=case,
            seed=seed,
            guided=guided,
            level=level,
            batch=BATCH,
            ids=part.ids,
            labels=part.labels.tolist(),
            network=meta,
            inputs=inputs,
            routes=list(data),
            steps=STEPS,
            schedule=rgb.grid(pur),
            field=ds.resources.tensor_digest([z]),
            images={k: ds.resources.tensor_digest([x]) for k, x in data.items()},
        )
        if not offset and case == "dev":
            assert all(info[k] == old[k] for k in ("images", "ids", "labels", "field", "schedule"))
        elif offset:
            assert len(inputs["excluded"]) == offset and set(old["ids"]) <= set(inputs["excluded"])
        print(case, info["routes"], "verified", flush=True)
        folder = ROOT / case
        atomic_json(folder / "protocol.json", info)
        for i, (key, x) in enumerate(data.items()):
            start = time.monotonic()
            path = folder / f"{i}.pt"
            token = dict(identity=json_hash(info), key=key)
            if path.with_suffix(".json").exists():
                ds.mp.cached(path, token)
                continue
            chunks = [
                batch(pur, a.to(device), b.to(device), guided)
                for a, b in zip(x.split(BATCH), z.split(BATCH), strict=True)
            ]
            ds.mp.stamped_save(path, {k: torch.cat([v[k] for v in chunks]) for k in chunks[0]}, token)
            print(case, key, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(201010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device(), sys.argv[1:] or CASES)
