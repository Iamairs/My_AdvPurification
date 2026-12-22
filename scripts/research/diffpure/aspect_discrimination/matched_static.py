"""Apply the identical PGD driver and seeds to the raw template readout on both cohorts."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source
from data import load,save,since,valid,write_rows
from report import csv_rows
from compare_templates import load_bank
from advpur.research.diffpure.aspect_discrimination import templates
from advpur.common.attacks import pgd
import adaptive
import second_cohort

BANKS = ("angle","pixels_kpp","texture_balanced")
FOLDER = OUT/"matched_static"


def protocol(spec):
    return dict(source=json_hash(spec),angle=read(DOC/"template_protocol.json")["hashes"]["angle"],
                controls=read(DOC/"appearance_protocol.json")["hashes"],batch=20,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(pgd.__file__),
                      Path(templates.__file__),Path(adaptive.__file__),Path(second_cohort.__file__))})


def inputs(spec,confirm):
    args = argparse.Namespace(batch=20,eot=4,loss="margin",count=100)
    if confirm:
        _,data,ids,config,_ = second_cohort.prepare(args)
    else:
        data,ids = adaptive.cohort(spec,100)
        config = adaptive.protocol(spec,args,ids)
    jobs = {"margin":config["config"]}
    if not confirm:
        jobs["ce"] = dict(config["config"],loss="ce",eot=2)
    return data,ids,jobs,config["search"]


def key(meta,ids,cohort,name,config,seed):
    return [json_hash(meta),json_hash(ids),cohort,name,json_hash(config),seed]


def path(cohort,name,loss):
    return FOLDER/cohort/(name+"_"+loss+".pt")


def run(device):
    init(device,.06)
    spec = source()
    cfg = protocol(spec)
    table = {r["sample"]:r for r in csv_rows(DOC/"appearance_status.csv") if r["stage"]=="test"}
    records,summary,settings = [],[],{}
    for cohort in ("primary","confirm"):
        d,ids,jobs,seed = inputs(spec,cohort=="confirm")
        settings[cohort] = dict(seed=seed,ids=ids,jobs=jobs)
        x,y = d["raw"],d["y"]
        if y.tolist()!=[int(table[s]["label"]) for s in ids]:
            raise ValueError("Mismatched class labels")
        for name in BANKS:
            net = templates.TemplateClassifier(load_bank(spec,name)).to(device)
            robust = torch.tensor([table[s][name]=="R" for s in ids])
            clean = torch.tensor([table[s][name]!="C" for s in ids])
            if not torch.equal(net(x.to(device)).argmax(1).cpu()==y,clean):
                raise ValueError("Clean predictions differ")
            for loss,params in jobs.items():
                tag = key(cfg,ids,cohort,name,params,seed)
                dest = path(cohort,name,loss)
                if not valid(dest,tag):
                    batches = []
                    start = time.monotonic()
                    for j in range(0,len(ids),cfg["batch"]):
                        sl = slice(j,j+cfg["batch"])
                        chip,label = x[sl].to(device),y[sl].to(device)
                        torch.manual_seed(seed+j)
                        batches.append(pgd.pgd_eot(net,chip,label,params).cpu())
                    save(dest,dict(adv=torch.cat(batches),seconds=since(start)),tag)
                z = load(dest,tag)
                adv = z["adv"]
                linf = (adv-x).abs().flatten(1).amax(1)
                pred = net(adv.to(device)).argmax(1).cpu()
                h = pred==y
                if (not torch.isfinite(adv).all() or adv.min()<0 or adv.max()>1 or linf.max()>8/255+2e-6
                        or (robust & ~h).any()):
                    raise ValueError("Budget or known protection violated")
                summary.append(dict(cohort=cohort,bank=name,loss=loss,n=len(ids),clean=int(clean.sum()),
                                    pgd=int(h.sum()),verified=int(robust.sum()),missed=int((h & ~robust).sum()),
                                    seconds=z["seconds"]))
                for i,s in enumerate(ids):
                    records.append(dict(cohort=cohort,bank=name,loss=loss,sample=s,label=int(y[i]),
                                        robust=int(robust[i]),clean=int(clean[i]),linf=float(linf[i]),pred=int(pred[i])))
                print(summary[-1],flush=True)
    write_rows(DOC/"matched_static.csv",summary)
    write_rows(DOC/"matched_static_images.csv",records)
    atomic_json(DOC/"matched_static_protocol.json",dict(config=cfg,cohorts=settings,device=device))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
