"""Fixed-schedule, paired nominal vs 8/255 training for predeclared pixel partitions."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import torch

from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source,write_once
from data import dev_data,load,save,since,valid,write_rows
from appearance_controls import OUTDIR,MODES,settings
from template_bank import ROOT,SIZE,protocol
from compare_templates import load_bank
from fit import get_records
from advpur.research.diffpure.aspect_discrimination import templates as t,margin_fit as fit

FOLDER = OUT/"margin"
BANKS = ("angle","pixels_kpp","texture_balanced","shuffle_2901","mean")
RADII = (0,8)


def config(spec):
    return dict(source=json_hash(protocol(spec)),appearance=json_hash(settings(spec)),
                methods=list(BANKS),radius=list(RADII),optimizer="Adam",lr=.001,
                floor=.00005,updates=60,full_batch=True,gap=.30,temperature=.1,weight=.1,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(fit.__file__))})


def identity(spec,mode,radius):
    return [json_hash(config(spec)),mode,radius]


def trained(spec,mode,radius):
    return load(FOLDER/f"{mode}_{radius}.pt",identity(spec,mode,radius))["weights"]


def train(spec,cfg,x,y,mode,radius):
    start = time.monotonic()
    w = load_bank(spec,mode)
    root,tag = (OUTDIR,settings(spec)) if mode in MODES else (ROOT,protocol(spec))
    membership = load(root/(mode+".pt"),[json_hash(tag),mode])["membership"]
    bins = w.shape[1]
    ids = y*bins+membership
    start_w = fit.normalize(w.flatten(0,1).float()/t.SCALE)
    params = torch.nn.Parameter(start_w.clone())
    opt = torch.optim.Adam([params],lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["updates"],eta_min=cfg["floor"])
    rows = []
    for step in range(cfg["updates"]):
        opt.zero_grad(set_to_none=True)
        norm = fit.normalize(params)
        loss,margin,drift = fit.objective(x,norm,start_w,y,ids,bins,radius/255,
                                         cfg["gap"],cfg["temperature"],cfg["weight"])
        loss.backward()
        if not torch.isfinite(params.grad).all() or not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        rows.append(dict(mode=mode,radius=radius,step=step+1,loss=float(loss.detach()),
                         lr=opt.param_groups[0]["lr"],assigned_positive=int((margin>0).sum()),
                         median_gap=float(margin.median()),mean_squared_drift=float(drift)))
        opt.step()
        sched.step()
    final = t.quantize(fit.normalize(params.detach())).view_as(w)
    t.check_precision(final)
    return dict(weights=final,history=rows,seconds=since(start),membership=json_hash(ids.tolist()))


def run():
    init("cpu",.1)
    torch.set_num_threads(6)
    spec = source()
    cfg = config(spec)
    write_once(FOLDER/"protocol.json",cfg)
    tr = dev_data(spec,"train")
    records = get_records()
    if tr["ids"]!=[r["sample"] for r in records] or tr["y"].tolist()!=[r["label"] for r in records]:
        raise ValueError("Wrong train order")
    x = t.crop(tr["raw"],SIZE)
    rows,hashes = [],{}
    for mode in BANKS:
        ids = set()
        for radius in RADII:
            key = identity(spec,mode,radius)
            path = FOLDER/f"{mode}_{radius}.pt"
            if not valid(path,key):
                save(path,train(spec,cfg,x,tr["y"],mode,radius),key)
            record = load(path,key)
            if len(record["history"])!=cfg["updates"]:
                raise ValueError("Incomplete training")
            rows.extend(record["history"])
            hashes[path.stem] = file_hash(path)
            ids.add(record["membership"])
            print(path.stem,record["history"][-1]["assigned_positive"],record["seconds"],flush=True)
        if len(ids)!=1:
            raise ValueError("Nonmatching assignments")
    write_rows(DOC/"margin_train.csv",rows)
    atomic_json(DOC/"margin_protocol.json",dict(config=cfg,hashes=hashes))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
