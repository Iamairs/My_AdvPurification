"""Generate one-step features under shared noise; selection is performed on validation only."""
from pathlib import Path
import sys
import time

import torch

from common import (OUT, DOC, ROUTES, atomic_json, begin, capture, dev_data,
                    evaluation, gpu_memory, json_hash, load, paths, read, save, sha, tr, valid)
from advpur.research.diffpure.reference_mechanism import filters

LEVELS = (20, 60, 100, 140, 180, 220, 260, 320, 400, 520, 700, 900)
METHODS = (["raw"] + [f"dm_{t}" for t in LEVELS] + [f"q_{t}" for t in (60, 180, 320)] +
           [f"gauss_{s}" for s in (.5, 1, 2, 4)] + ["median_3", "median_5", "wiener_5"] +
           [f"add_{sigma}" for sigma in (4, 8, 16, 32, 64)])
BS = 12


def cohort(spec, split, device):
    if split == "test":
        data = evaluation(spec)
        assert data["ids"] == spec["ids"]["test"]
        inputs = {k: data[key] for k, key in ROUTES.items()}
        bs = 10
        rng = torch.Generator(device=device).manual_seed(772)
    else:
        data = dev_data(spec, split)
        inputs = {"clean": data["raw"]}
        if split == "val":
            inputs["pgd"] = data["raw_current"]
        bs = capture.BS
    noise = []
    for j in range(0, len(data["ids"]), bs):
        if split != "test":
            rng = torch.Generator(device=device).manual_seed(capture.SEEDS[split]+j)
        v = torch.randn(data["raw"][j:j+bs].shape, device=device, generator=rng)
        noise.append(v.cpu())
    return data["ids"], data["y"], inputs, torch.cat(noise)


def key(spec, name, split):
    return [json_hash(spec), name, split, BS, sha(__file__), sha(filters.__file__), sha(tr.__file__)]


def path(name, split):
    return OUT/"sweep"/name/(split+".pt")


def results(spec, name, split):
    return load(path(name, split), key(spec, name, split))


@torch.no_grad()
def extract(net, pur, name, group, device, fn=None):
    ids, y, inputs, noise = group
    views, errors, drifts = {}, {}, {}
    clean_out = []
    for route, batch in inputs.items():
        stats, error, drift = [], [], []
        for j in range(0, len(batch), BS):
            sl = slice(j, j+BS)
            x, eps = batch[sl].to(device), noise[sl].to(device)
            z = filters.transform(name, pur, x, eps) if fn is None else fn(x, eps)
            state, _ = tr.responses(net, z)
            if not torch.isfinite(state).all() or z.min() < 0 or z.max() > 1:
                raise ValueError(f"Invalid transform {name}")
            z = z.cpu()
            if route == "clean":
                clean_out.append(z)
            stats.append(state.cpu())
            error.append((z-inputs["clean"][sl]).flatten(1).square().mean(1).sqrt()*255)
            drift.append((z-clean_out[j//BS]).flatten(1).square().mean(1).sqrt()*255)
        views[route], errors[route], drifts[route] = torch.cat(stats), torch.cat(error), torch.cat(drift)
    return dict(ids=ids, y=y, stats=views, error=errors, drift=drifts)


def main(device, mode):
    spec = begin(device)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    if mode == "dev":
        splits, methods = ("train", "val"), METHODS
    elif mode == "test":
        splits, methods = ("test",), read(DOC/"selection.json")["confirm"]
    else:
        raise ValueError(mode)
    for split in splits:
        cohort_data = cohort(spec, split, device)
        start = time.monotonic()
        for name in methods:
            p, identity = path(name, split), key(spec, name, split)
            if valid(p, identity):
                continue
            data = extract(net, pur, name, cohort_data, device)
            save(p, data, identity)
            print(split, name, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        atomic_json(DOC/f"sweep_{split}.json", dict(input=json_hash(cohort_data[0]), n=len(cohort_data[0]),
                    source=json_hash(spec), methods=methods, script=sha(__file__), filters=sha(filters.__file__),
                    device=device, torch=str(torch.__version__), peak=gpu_memory(device), bs=BS,
                    seconds=time.monotonic()-start))


if __name__ == "__main__":
    main(*sys.argv[1:])
