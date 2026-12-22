"""Fresh fixed-classifier inputs on the seven EOC-2 VV test vehicles, ten-class decisions."""
import argparse
import csv
from pathlib import Path
import time

import torch

from paths import DOC,OUT,source,init,read,classifier,purifier,atomic_json,write_once,json_hash,file_hash
from data import combine,load,save,valid,since,gpu_memory
from advpur.common.attacks.pgd import pgd_eot
from advpur.research.diffpure.aspect_discrimination.chain import ddim


def raw_vv():
    catalog = read(OUT/"vv_catalog.json")
    raw = load(OUT/"vv_raw.pt",catalog["ids_hash"])
    with (DOC/"vv_angles.csv").open(encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    for r in meta:
        r.update(label=int(r["label"]),az=float(r["az"]),depression=float(r["depression"]))
    if json_hash(meta)!=catalog["ids_hash"] or raw["ids"]!=[r["sample"] for r in meta]:
        raise ValueError("VV metadata changed")
    if raw["y"].tolist()!=[r["label"] for r in meta]:
        raise ValueError("VV labels changed")
    return raw,meta


def get_vv(spec):
    path = OUT/"vv"
    cfg = read(path/"protocol.json")
    done = read(path/"complete.json")
    if cfg["source"]!=json_hash(spec) or done["protocol"]!=json_hash(cfg):
        raise ValueError("VV protocol mismatch")
    x,meta = raw_vv()
    views = combine(load(path/f"{j:04d}.pt",[done["protocol"],j])
                    for j in range(0,len(x["ids"]),cfg["batch"]))
    if x["ids"]!=views["ids"] or not torch.equal(x["y"],views["y"]):
        raise ValueError("VV pairing mismatch")
    views["raw"] = x["x"].float()/255
    return views,meta


def collect(device):
    init(device,.17)
    start = time.monotonic()
    spec = source()
    net,pur = classifier(spec,device),purifier(spec,device)
    raw,_ = raw_vv()
    cfg = dict(norm="linf",epsilon=8/255,step_size=2/255,steps=20,random_start=True,
               loss="ce",eot=1,restarts=1)
    path = OUT/"vv"
    bs = 32
    protocol = dict(batch=bs,source=json_hash(spec),catalog=read(OUT/"vv_catalog.json"),
                    attack=cfg,code=file_hash(Path(__file__)),seed=981300)
    key = json_hash(protocol)
    write_once(path/"protocol.json",protocol)
    for j in range(0,len(raw["ids"]),bs):
        target = path/f"{j:04d}.pt"
        if valid(target,[key,j]):
            continue
        x = raw["x"][j:j+bs].to(device).float()/255
        y = raw["y"][j:j+bs].to(device)
        torch.manual_seed(981300+j)
        pgd = pgd_eot(net,x,y,cfg)
        with torch.no_grad():
            noise = torch.randn_like(x)
            clean,att = ddim(pur,x,noise),ddim(pur,pgd,noise)
            if not torch.isfinite(clean).all() or not torch.isfinite(att).all():
                raise ValueError("Nonfinite VV trajectory")
            data = dict(ids=raw["ids"][j:j+bs],y=y.cpu(),clean=clean.cpu(),pgd=att.cpu(),raw_pgd=pgd.cpu())
            save(target,data,[key,j])
        if j%(bs*10)==0:
            print(j+len(y),since(start),gpu_memory(device),flush=True)
    atomic_json(path/"complete.json",dict(protocol=key,seconds=since(start),peak=gpu_memory(device)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    collect(p.parse_args().device)
