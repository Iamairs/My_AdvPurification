"""Paired clean augmentation, positional tests and out-of-vehicle inputs for fixed q/t pairs."""
import sys
import time

import torch

from common import (DOC, OUT, begin, capture, gpu_memory, json_hash, load, paths, read,
                    read_csv, save, sha, tr, valid)
from advpur.research.diffpure.reference_mechanism import ablation
from cross_vehicle import get_vv
from noise_matrix import data as matrix
from position import OFFSETS
import transfer as tf
from sweep import BS, cohort
import replicates as rp

ROOT = OUT/"position_features"
NEW = ((7, -5), (-11, 3))
TEST = OFFSETS+NEW
CONDITIONS = ((180, 180), (100, 180), (180, 260))
ROUTES = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")
SEED = 303901


def shift_one(x, offset):
    return capture.shift(x, *offset) if offset != (0, 0) else x


def random_offsets(n, index):
    valid = [(y, x) for y in range(-10, 11) for x in range(-10, 11) if (y, x) not in TEST]
    rng = torch.Generator().manual_seed(SEED+index)
    chosen = torch.randint(len(valid), (n,), generator=rng)
    return [valid[i] for i in chosen.tolist()]


def place(x, offsets):
    if len(x) != len(offsets):
        raise ValueError("Missing offsets")
    return torch.cat([shift_one(a, offset) for a, offset in zip(x.split(1), offsets)])


def key(meta, stage, q, t, name):
    return ROOT/stage/f"{q}_{t}_{name}.pt", [json_hash(meta), stage, q, t, name]


def checkpoint(meta, stage, q, t, name, net, pur, device, x, eps):
    file, identity = key(meta, stage, q, t, name)
    if not valid(file, identity):
        assert x.shape == eps.shape
        outputs = []
        for j in range(0, len(x), BS):
            sl = slice(j, j+BS)
            z = ablation.estimate(pur.process, pur.noise_model, x[sl].to(device), eps[sl].to(device), q, t)
            stats = tr.responses(net, z)[0]
            if not torch.isfinite(stats).all():
                raise ValueError("Nonfinite first-step features")
            outputs.append(stats.cpu())
        save(file, torch.cat(outputs), identity)
    return load(file, identity)


@torch.no_grad()
def main(device):
    start = time.monotonic()
    spec = begin(device)
    net, _, group, _ = tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    source = read(DOC/"noise_matrix.json")
    assert source["source"] == json_hash(spec) and source["code"] == sha(ablation.__file__)
    ids, _, views, _ = cohort(spec, "train", device)
    clean = views["clean"]
    assert matrix(spec, source, 180, 180, "train")["ids"] == ids
    meta = dict(parent=json_hash(source), seed=SEED, conditions=[list(p) for p in CONDITIONS],
                split=json_hash(ids), transfer=json_hash(group), script=sha(__file__), code=sha(ablation.__file__),
                shifts=sha(capture.__file__), offsets=[list(o) for o in TEST], device=device,
                train_views=4, batch=BS, torch=str(torch.__version__), routes=list(ROUTES))
    paths.write_once(DOC/"position_features.json", meta)
    def report(*args):
        print(*args, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
    for k in (1, 2, 3):
        rng = torch.Generator(device=device).manual_seed(SEED+100*k)
        noise = torch.cat([torch.randn(b.shape, device=device, generator=rng).cpu() for b in clean.split(BS)])
        for kind, x in (("fixed", clean), ("shift", place(clean, random_offsets(len(clean), k)))):
            checkpoint(meta, "train", 180, 180, f"{kind}_{k}", net, pur, device, x, noise)
            report("train", k, kind)
    batches = [tf.inputs(group, j) for j in range(0, 200, 10)]
    eps = torch.cat([torch.randn(b["views"]["clean"]["x"].shape, device=device,
                                 generator=torch.Generator(device=device).manual_seed(group["noise"]+100*j)).cpu()
                     for j, b in zip(range(0, 200, 10), batches)])
    for q, t in CONDITIONS:
        for route in ROUTES:
            x = torch.cat([b["views"][route]["x"] for b in batches])
            for dy, dx in TEST:
                value = shift_one(x, (dy, dx))
                checkpoint(meta, "transfer", q, t, f"{route}_{dy}_{dx}", net, pur, device, value, eps)
            report("transfer", q, t, route)
    vv, _ = get_vv(spec)
    test_ids, _, inputs, _ = cohort(spec, "test", device)
    assert json_hash(test_ids) == read(DOC/"replicates.json")["ids"]
    for q, t in CONDITIONS[1:]:
        assert matrix(spec, source, q, t, "test")["ids"] == test_ids
        for route, name in (("clean", "raw"), ("pgd", "raw_pgd")):
            x = vv[name]
            noise = torch.cat([torch.randn(x[j:j+BS].shape, device=device,
                                generator=torch.Generator(device=device).manual_seed(420260+j)).cpu()
                               for j in range(0, len(x), BS)])
            checkpoint(meta, "vehicle", q, t, route, net, pur, device, x, noise)
            report("vehicle", q, t, route)
        for seed in rp.SEEDS[1:]:
            eps = rp.noise_like(inputs["clean"], device, seed)
            for rt, x in inputs.items():
                checkpoint(meta, "soc", q, t, f"{seed}_{rt}", net, pur, device, x, eps)
            report("soc", q, t, seed)


if __name__ == "__main__":
    main(sys.argv[1])
