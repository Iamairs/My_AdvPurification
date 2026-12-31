import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.paired_displacement import datasets as ds, model

from advpur.common.artifacts import json_hash

CASES = {"mstar": (180,), "cifar10": (70, 100), "fresh": (70, 100), "held": (70,), "mstar2": (180,)}


def prefix(case, level):
    return f"{case}_{level}"


def cachedir(case, level):
    return ds.TEMP / prefix(case, level)


@torch.no_grad()
def observe(case, device):
    dataset = "mstar" if case.startswith("mstar") else "cifar10"
    cfg, make, reader, meta = ds.prepare(dataset, device)
    if dataset == "mstar":
        part, data, info = ds.take_mstar(cfg, case == "mstar2")
    else:
        part, data, info = ds.take_cifar(
            cfg, reader, device, {"cifar10": 0, "fresh": 400, "held": 600}[case]
        )
    assert len(set(part.ids)) == 200 and set(part.ids).isdisjoint(info.get("excluded", []))
    seeds = [101010, 106010] if case != "fresh" else [111010, 116010]
    if case == "held":
        seeds = [121010, 126010]
    if case == "mstar2":
        seeds = [131010, 136010]
    z, w = [ds.mp.field(part.clean, s, device) for s in seeds]
    batch = 40 if dataset == "mstar" else 100
    for level in CASES[case]:
        pur = make(level)
        identity = dict(
            case=case,
            level=level,
            seeds=seeds,
            batch=batch,
            network=meta,
            inputs=info,
            sigma=model.PairedDDIM(pur).sigma,
            ids=part.ids,
            labels=part.labels.tolist(),
            routes=list(data),
            fields=ds.resources.tensor_digest([z, w]),
            images={k: ds.resources.tensor_digest([x]) for k, x in data.items()},
        )
        directory = cachedir(case, level)
        stamp = json_hash(identity)
        atomic_json(directory / "protocol.json", identity)
        for i, (key, x) in enumerate(data.items()):
            path = directory / f"{i}.pt"
            token = dict(identity=stamp, key=key)
            if path.with_suffix(".json").is_file():
                ds.mp.cached(path, token)
                continue
            start = time.monotonic()
            out = {"x": x, "z": z}
            for name, noise in zip(("plus", "minus", "ind"), (z, -z, w)):
                pairs = [
                    model.trace(pur, a.to(device), b.to(device))
                    for a, b in zip(x.split(batch), noise.split(batch), strict=True)
                ]
                if name == "plus":
                    out["first"] = torch.cat([p.cpu() for p, _ in pairs])
                out[name] = torch.cat([p.cpu() for _, p in pairs])
            ds.mp.stamped_save(path, out, token)
            print(
                case,
                level,
                key,
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            observe(case, ds.cp.only_device())
