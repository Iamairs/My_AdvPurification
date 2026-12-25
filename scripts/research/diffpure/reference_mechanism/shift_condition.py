"""Clean-only translation training and held-out translations at q=100, t=180."""
import sys
import time

import torch

from common import DOC, OUT, begin, gpu_memory, json_hash, paths, save, sha, tr, valid
import position_features as obs
from position_fit import variants
from sweep import BS, cohort
import transfer as tf

EXTRA = ((5, 9), (-9, -5), (10, 4), (-4, -10))
TEST = obs.TEST+EXTRA
ROOT = OUT/"shift_condition"
LEVEL = (100, 180)


def offsets(n, index):
    valid_pairs = [(y, x) for y in range(-10, 11) for x in range(-10, 11) if (y, x) not in TEST]
    generator = torch.Generator().manual_seed(obs.SEED+index)
    choices = torch.randint(len(valid_pairs), (n,), generator=generator)
    return [valid_pairs[i] for i in choices.tolist()]


def key(meta, stage, name):
    return ROOT/stage/(name+".pt"), [json_hash(meta), stage, name]


def checkpoint(meta, stage, name, net, pur, device, x, eps):
    file, identity = key(meta, stage, name)
    if not valid(file, identity):
        assert x.shape == eps.shape
        outputs = []
        for j in range(0, len(x), BS):
            sl = slice(j, j+BS)
            z = obs.ablation.estimate(pur.process, pur.noise_model, x[sl].to(device), eps[sl].to(device), *LEVEL)
            stats = tr.responses(net, z)[0]
            if not torch.isfinite(stats).all():
                raise ValueError("Nonfinite first-step features")
            outputs.append(stats.cpu())
        save(file, torch.cat(outputs), identity)


@torch.no_grad()
def main(device):
    start = time.monotonic()
    spec = begin(device)
    net, _, group, _ = tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    prior, _ = variants(spec)
    ids, _, views, _ = cohort(spec, "train", device)
    clean = views["clean"]
    assert prior["split"] == json_hash(ids) and prior["transfer"] == json_hash(group)
    train_offsets = {k: offsets(len(ids), k) for k in (1, 2, 3)}
    assert not any(set(v) & set(TEST) for v in train_offsets.values())
    meta = dict(parent=json_hash(prior), seed=obs.SEED, level=list(LEVEL), script=sha(__file__),
                shifts={str(k): json_hash(v) for k, v in train_offsets.items()},
                offsets=[list(o) for o in TEST], device=device, train_views=4, batch=BS,
                torch=str(torch.__version__), routes=list(obs.ROUTES))
    paths.write_once(DOC/"shift_condition.json", meta)
    for k in train_offsets:
        rng = torch.Generator(device=device).manual_seed(obs.SEED+100*k)
        noise = torch.cat([torch.randn(b.shape, device=device, generator=rng).cpu() for b in clean.split(BS)])
        for kind, x in (("fixed", clean), ("shift", obs.place(clean, train_offsets[k]))):
            checkpoint(meta, "train", f"{kind}_{k}", net, pur, device, x, noise)
            print(k, kind, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
    batches = [tf.inputs(group, j) for j in range(0, 200, 10)]
    eps = torch.cat([torch.randn(b["views"]["clean"]["x"].shape, device=device,
                                generator=torch.Generator(device=device).manual_seed(group["noise"]+100*j)).cpu()
                     for j, b in zip(range(0, 200, 10), batches)])
    for rt in obs.ROUTES:
        x = torch.cat([b["views"][rt]["x"] for b in batches])
        for dy, dx in EXTRA:
            checkpoint(meta, "transfer", f"{rt}_{dy}_{dx}", net, pur, device, obs.shift_one(x, (dy, dx)), eps)
        print(rt, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
