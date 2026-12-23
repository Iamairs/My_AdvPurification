"""Reproducible, one-process collection of repeated DDIM and unseen-view endpoints."""
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (DOC, ROOT, atomic_json, dev_data, file_hash, gpu_memory, init,
                        json_hash, load, paths, read, save, source, write_rows)
from data import valid
from external_views import get_extra
from advpur.common.attacks import pgd
from advpur.research.diffpure.aspect_discrimination.chain import ddim

DEST = DOC.parent / "v3/results"
OUT = ROOT / "v3"
BS = 16
ATTACK = dict(norm="linf", epsilon=8/255, step_size=2/255, steps=20, random_start=True,
              loss="ce", eot=1, restarts=1)


def setup(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device, .068)
    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)


def config(spec, stage, data):
    return dict(stage=stage, source=json_hash(spec), bs=BS, ids=json_hash(data["ids"]),
                draws=8 if stage == "val" else 1, attack=ATTACK if stage != "val" else "cached",
                seed={"val": 570000, "dep30": 580000, "cv": 590000}[stage],
                script=file_hash(Path(__file__)), torch=str(torch.__version__))


def cached(spec, stage, data):
    cfg = config(spec, stage, data)
    folder = OUT/stage
    if read(folder/"complete.json")["cfg"] != cfg:
        raise ValueError("Cache identity changed")
    for j in range(0, len(data["ids"]), BS):
        b = load(folder/f"{j:04d}.pt", [json_hash(cfg), j])
        if b["ids"] != data["ids"][j:j+BS]:
            raise ValueError("Chip order changed")
        yield j, b


def collect(device, stages):
    setup(device)
    spec = source()
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    for stage in stages:
        start = time.monotonic()
        data = dev_data(spec,"val") if stage=="val" else get_extra(spec,stage)[0]
        cfg = config(spec,stage,data)
        folder = OUT/stage
        paths.write_once(folder/"protocol.json",cfg)
        n = len(data["ids"])
        for j in range(0,n,BS):
            path = folder/f"{j:04d}.pt"
            key = [json_hash(cfg), j]
            if valid(path,key):
                continue
            sl = slice(j,j+BS)
            x, y = data["raw"][sl].to(device), data["y"][sl].to(device)
            seed = cfg["seed"] + j
            if stage == "val":
                adv = data["raw_current"][sl].to(device)
            else:
                torch.manual_seed(seed+9)
                adv = pgd.pgd_eot(net,x,y,ATTACK)
            if (not torch.isfinite(adv).all() or (adv-x).abs().max()>8/255+2e-6
                    or adv.min()<0 or adv.max()>1):
                raise ValueError("Bad fixed input")
            views = []
            with torch.no_grad():
                for i in range(cfg["draws"]):
                    torch.manual_seed(seed+i)
                    noise = torch.randn_like(x)
                    z = torch.stack([ddim(pur,v,noise) for v in (x,adv)])
                    if not torch.isfinite(z).all():
                        raise ValueError("Invalid DDIM")
                    views.append(z.cpu())
            save(path,dict(ids=data["ids"][sl],adv=adv.cpu(),z=torch.stack(views)),key)
            if j%(BS*8)==0:
                print(stage,j,n,round(time.monotonic()-start,1),gpu_memory(device),flush=True)
        meta = dict(cfg=cfg,device=device,peak=gpu_memory(device),seconds=time.monotonic()-start)
        atomic_json(folder/"complete.json",meta)
        atomic_json(DEST/f"cache_{stage}.json",meta)
        print(stage,"done",meta,flush=True)


if __name__=="__main__":
    collect(sys.argv[1],sys.argv[2:])
