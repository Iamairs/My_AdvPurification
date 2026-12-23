"""Reproduce the original paired noise, cache first-step observations for fixed input analysis."""
from pathlib import Path
import sys
import time

import torch

from capture import (DOC, OUT, atomic_json, evaluation, file_hash, gpu_memory, init, json_hash,
                     load, paths, read, save, source, tr, valid)
from advpur.research.diffpure import trajectory_readout as readout

DEST = DOC / "fixed"
ROOT = OUT / "fixed"
ROUTES = {"clean": "raw", "pgd": "raw_pgd", "aa": "raw_aa"}


def protocol(spec, stage):
    _, split, n, seed, _ = next(p for p in spec["plans"] if p[0] == stage)
    if split != "test" or stage not in ("test", "repeat"):
        raise ValueError("Expected fixed test inputs")
    return dict(stage=stage, n=n, seed=seed, batch=spec["batch"], source=json_hash(spec),
                ids=json_hash(spec["ids"][split][:n]), script=file_hash(Path(__file__)),
                response=file_hash(Path(tr.__file__)), readout=file_hash(Path(readout.__file__)))


def paired(spec, stage):
    data = evaluation(spec, stage)
    meta = protocol(spec, stage)
    if len(set(data["ids"])) != meta["n"] or json_hash(data["ids"]) != meta["ids"]:
        raise ValueError("Test order or identifiers have changed")
    return meta, data


def observations(spec, stage):
    meta, data = paired(spec, stage)
    folder = ROOT / stage
    if read(folder/"complete.json")["protocol"] != meta:
        raise ValueError("Mismatched first-step cache")
    parts = [load(folder/f"{j:04d}.pt", [json_hash(meta), j])
             for j in range(0, meta["n"], meta["batch"])]
    if [v for part in parts for v in part["ids"]] != data["ids"]:
        raise ValueError("First-step and DDIM inputs differ")
    return data, {route: torch.cat([part[route] for part in parts]) for route in ROUTES}


@torch.no_grad()
def main(device):
    init(device, .075)
    spec = source()
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    for stage in ("test", "repeat"):
        meta, data = paired(spec, stage)
        folder = ROOT / stage
        paths.write_once(folder/"protocol.json", meta)
        rng = torch.Generator(device=device).manual_seed(meta["seed"])
        start = time.monotonic()
        n, bs = meta["n"], meta["batch"]
        for j in range(0, n, bs):
            sl = slice(j, j+bs)
            keys = data["ids"][sl]
            noise = torch.randn((len(keys), 1, 128, 128), device=device, generator=rng)
            path, identity = folder/f"{j:04d}.pt", [json_hash(meta), j]
            if valid(path, identity):
                continue
            result = dict(ids=keys)
            for route, key in ROUTES.items():
                x = data[key][sl].to(device)
                first = readout.first_estimate(pur, x, noise)
                if j == 0 or j+bs >= n:
                    check, _, end = tr.trajectory(pur, x, noise)
                    torch.testing.assert_close(first, check, atol=0, rtol=0)
                    torch.testing.assert_close(end.cpu(), data[route][sl], atol=0, rtol=0)
                stats, _ = tr.responses(net, first)
                if not torch.isfinite(stats).all():
                    raise ValueError("Nonfinite first-step statistics")
                result[route] = stats.cpu()
            save(path, result, identity)
            if j % 500 == 0:
                print(stage, j+len(keys), "elapsed", round(time.monotonic()-start, 2),
                      "peak MiB", gpu_memory(device), flush=True)
        record = dict(protocol=meta, device=device, gpu=torch.cuda.get_device_name(device),
                      torch=str(torch.__version__), peak_mib=gpu_memory(device),
                      seconds=round(time.monotonic()-start, 2))
        atomic_json(folder/"complete.json", record)
        atomic_json(DEST/(stage+"_first.json"), record)
        print(stage, record, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
