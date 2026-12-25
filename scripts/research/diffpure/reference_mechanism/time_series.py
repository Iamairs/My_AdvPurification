"""Collect every predicted-clean response and matched local interventions on development data."""
from pathlib import Path
import math
import sys
import time
from unittest.mock import patch

import torch

from common import (OUT, DOC, atomic_json, begin, capture, fetch, gpu_memory, json_hash, load,
                    paths, read, save, sha, tr, valid)
from sweep import BS, cohort, filters

STEPS = torch.linspace(0, 179, 20).round().long().flip(0).tolist()
PROBE = (0, 4, 9, 14, 17, 18, 19)
ROOT = OUT/"trajectory"


def meta(spec, split, ids):
    return dict(source=json_hash(spec), split=split, ids=json_hash(ids), n=len(ids), bs=BS, times=STEPS,
                module=sha(tr.__file__), filters=sha(filters.__file__), script=sha(__file__),
                observed=list(PROBE), original=sha(capture.__file__))


def replay(pur, net, x, noise):
    state, _ = filters.corrupt(pur.process, x, noise, 180)
    frames, states, ticks = [], [], []
    original = pur.process.p_mean_variance

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        states.append((args[1]+1)*.5)
        frames.append((result["pred_xstart"]+1)*.5)
        ticks.append(args[2][0])
        return result

    with patch.object(pur.process, "p_mean_variance", observe):
        end = ((pur._reverse(state)+1)*.5).clamp(0, 1)
    if torch.stack(ticks).tolist() != STEPS:
        raise ValueError("Unregistered DDIM steps")
    torch.testing.assert_close(frames[-1], end, rtol=0, atol=0)
    stats = torch.stack([tr.responses(net, z)[0] for z in frames], 1)
    if not torch.isfinite(stats).all():
        raise ValueError("Nonfinite descriptor")
    return stats, torch.stack(frames, 1), torch.stack(states, 1)


def size(v):
    return v.flatten(2).square().mean(2).sqrt()*255


def paired(pur, net, x, adv, noise, clean, attacked):
    _, z, state = clean
    _, za, state_a = attacked
    dz, d = za-z, state_a-state
    alpha = torch.as_tensor(pur.process.alphas_cumprod, device=x.device, dtype=x.dtype)
    a = alpha[STEPS][None, :, None, None, None]
    # At equal x_t difference d, direct input propagation alone is d/sqrt(a).
    # All prediction and clipping effects are included in the residual.
    direct = d/a.sqrt()
    rest = dz-direct
    bs = torch.cat((a[:, 1:], torch.ones_like(a[:, :1])), 1)
    propagate = ((1-bs)/(1-a)).sqrt()
    mix = bs.sqrt()-propagate*a.sqrt()
    next_d = torch.cat((d[:, 1:], dz[:, -1:]), dim=1)
    torch.testing.assert_close(propagate*d + mix*dz, next_d, atol=2e-6, rtol=2e-5)
    cosine = lambda u, v: torch.nn.functional.cosine_similarity(u.flatten(2), v.flatten(2), dim=2)
    raw = (adv-x)[:, None].expand_as(dz)
    smooth = torch.nn.functional.avg_pool2d(dz.flatten(0, 1), 8).view(*dz.shape[:2], 1, 16, 16)
    info = dict(state_rms=size(d), clean_hat_rmse=size(z-x[:, None]), image_rms=size(dz),
                coarse_rms=size(smooth), direct_rms=size(direct), change_rms=size(rest),
                residual_cos=cosine(rest, direct), input_cos=cosine(dz, raw),
                retention=(dz*direct).flatten(2).sum(2)/direct.flatten(2).square().sum(2).clamp_min(1e-12))
    # Re-noise the original input at the same t to remove all earlier reverse steps.
    reboot = {}
    for i in PROBE:
        local = [filters.transform(f"dm_{STEPS[i]+1}", pur, v, noise) for v in (x, adv)]
        if i == 0:
            torch.testing.assert_close(local[0], z[:, i], rtol=0, atol=0)
            torch.testing.assert_close(local[1], za[:, i], rtol=0, atol=0)
        reboot[i] = size((local[1]-local[0])[:, None])[:, 0]
    info["restart"] = torch.stack([reboot[i] for i in PROBE], 1)
    return {k: v.cpu() for k, v in info.items()}


def retrieve(spec, split):
    folder = ROOT/split
    identity = read(folder/"protocol.json")
    if read(folder/"complete.json")["key"] != json_hash(identity):
        raise ValueError("Incomplete trajectory collection")
    parts = [load(folder/f"{j:04d}.pt", [json_hash(identity), j])
             for j in range(0, identity["n"], BS)]
    ids = [s for p in parts for s in p["ids"]]
    if identity != meta(spec, split, ids):
        raise ValueError("Trajectory fingerprint changed")
    result = dict(ids=ids, y=torch.cat([p["y"] for p in parts]),
                  clean=torch.cat([p["clean"] for p in parts]))
    if split == "val":
        result["pgd"] = torch.cat([p["pgd"] for p in parts])
        result["paired"] = {k: torch.cat([p["paired"][k] for p in parts]) for k in parts[0]["paired"]}
    return result


@torch.no_grad()
def main(device):
    spec = begin(device)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    for split in ("train", "val"):
        ids, y, inputs, eps = cohort(spec, split, device)
        cfg = meta(spec, split, ids)
        folder = ROOT/split
        paths.write_once(folder/"protocol.json", cfg)
        start = time.monotonic()
        for j in range(0, len(y), BS):
            path, key = folder/f"{j:04d}.pt", [json_hash(cfg), j]
            if valid(path, key):
                continue
            sl = slice(j, j+BS)
            x, noise = inputs["clean"][sl].to(device), eps[sl].to(device)
            clean = replay(pur, net, x, noise)
            record = dict(ids=ids[sl], y=y[sl], clean=clean[0].cpu())
            if split == "val":
                adv = inputs["pgd"][sl].to(device)
                attacked = replay(pur, net, adv, noise)
                record.update(pgd=attacked[0].cpu(), paired=paired(pur, net, x, adv, noise, clean, attacked))
            save(path, record, key)
            if j % 240 == 0:
                print(split, j, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        record = dict(key=json_hash(cfg), seconds=round(time.monotonic()-start, 2), config=cfg,
                      peak=gpu_memory(device), device=device, torch=str(torch.__version__))
        atomic_json(folder/"complete.json", record)
        atomic_json(DOC/f"time_{split}.json", record)
        print(split, "complete", record["seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
