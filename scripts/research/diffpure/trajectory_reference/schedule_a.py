"""Matched noise and fixed inputs for the sampler comparison."""
from collections import Counter
from pathlib import Path
import sys
import time

import torch

from capture import (DOC, OUT, atomic_json, file_hash, gpu_memory, init, json_hash, load,
                     paths, read, save, source, valid, write_rows)
from fixed_first import ROUTES, observations
from advpur.common.models import diffusion
from advpur.methods.diffpure import sde

DEST = DOC / "schedule"
CACHE = OUT / "schedule"
N, BS = 100, 10
PLANS = dict(A1=("ddim", 20), A2=("ddim", 40), A3=("ddim", 80), A4=("ddim", 180),
             A5=("ddpm", 180), A6=("sde", 120), A7=("sde", 180))


def prepare(device):
    init(device, .18)
    spec = source()
    data, first = observations(spec, "test")
    keys = data["ids"][:N]
    assert set(Counter(data["y"][:N].tolist()).values()) == {10}
    assert spec["batch"] == BS and ["test", "test", 2425, 772, 20261221] in spec["plans"]
    net, pur = paths.classifier(spec, device).eval(), paths.purifier(spec, device)
    rng = torch.Generator(device=device).manual_seed(772)
    noise = torch.cat([torch.randn((BS, 1, 128, 128), generator=rng, device=device)
                       for _ in range(0, N, BS)])
    DEST.mkdir(parents=True, exist_ok=True)
    return spec, data, first, keys, net, pur, noise


def sampler(pur, mode, steps):
    level = steps if mode == "sde" else 180
    cfg = dict(pur.sampling, sampler=mode, sampling_steps=steps, noise_steps=level)
    if mode == "sde":
        cfg["sde"] = dict(cfg["sde"], gradient="direct", use_bm=True)
        return sde.SDEPurifier(pur.model, pur.model_config, cfg).eval()
    return diffusion.DiffusionPurifier(pur.model, pur.process, pur.model_config, cfg).eval()


def batch_rows(method, route, data, sl, net, raw, base):
    z = raw.clamp(0, 1)
    if not torch.isfinite(raw).all():
        raise ValueError("Non-finite image")
    logits = net(z)
    original = net(raw) if method in ("A6", "A7") else logits
    if not torch.isfinite(logits).all() or not torch.isfinite(original).all():
        raise ValueError("Non-finite classification")
    clean = data["raw"][sl].to(z)
    values = dict(label=data["y"][sl], pred=logits.argmax(1), native=original.argmax(1),
                  rms=(z-base).flatten(1).square().mean(1).sqrt()*255,
                  error=(z-clean).flatten(1).square().mean(1).sqrt()*255,
                  max_delta=(z-base).flatten(1).abs().amax(1)*255)
    cpu = {k: v.tolist() for k, v in values.items()}
    return [dict(method=method, route=route, sample=sid, **{k: v[i] for k, v in cpu.items()})
            for i, sid in enumerate(data["ids"][sl])]


def run_plan(name, key, execute, device):
    start = time.monotonic()
    rows = []
    for j in range(0, N, BS):
        path = CACHE/name/f"{j:04d}.pt"
        identity = [key, name, j]
        if not valid(path, identity):
            save(path, execute(slice(j, j+BS), j), identity)
        rows.extend(load(path, identity))
    write_rows(DEST/f"{name}.csv", rows)
    stats = dict(key=key, elapsed=round(time.monotonic()-start, 2), peak_mib=gpu_memory(device),
                 hits={r: sum(v["pred"] == v["label"] for v in rows if v["route"] == r)
                       for r in ROUTES})
    atomic_json(CACHE/name/"completed.json", stats)
    print(name, stats, flush=True)


@torch.no_grad()
def main(device):
    spec, data, _, keys, net, pur, noise = prepare(device)
    meta = dict(source=json_hash(spec), ids=keys, torch=str(torch.__version__), device=device,
                gpu=torch.cuda.get_device_name(device), seed=772, batch=BS, secondary_seed=25000,
                plans={k: list(v) for k, v in PLANS.items()}, script=file_hash(Path(__file__)),
                diffusion=file_hash(Path(diffusion.__file__)), sde=file_hash(Path(sde.__file__)))
    paths.write_once(DEST/"A.json", meta)
    for name, (mode, steps) in PLANS.items():
        model = sampler(pur, mode, steps)

        def execute(sl, j):
            rows = []
            for route, key in ROUTES.items():
                x, base = data[key][sl].to(device), data[route][sl].to(device)
                if mode == "sde":
                    raw = model(x, noise=noise[sl], brownian_entropy=25000+j)
                else:
                    torch.manual_seed(25000+j)
                    t = torch.full((len(x),), 179, device=device, dtype=torch.long)
                    state = pur.process.q_sample(2*x-1, t, noise=noise[sl])
                    raw = (model._reverse(state)+1)/2
                    if name == "A1":
                        torch.testing.assert_close(raw.clamp(0, 1), base, atol=0, rtol=0)
                rows.extend(batch_rows(name, route, data, sl, net, raw, base))
            return rows

        run_plan(name, json_hash(meta), execute, device)


if __name__ == "__main__":
    main(sys.argv[1])
