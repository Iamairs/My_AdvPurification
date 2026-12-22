"""Independent PGD and budget curves for the assigned-margin template models."""
from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, file_hash, init, json_hash, read, source
from data import load, save, since, valid, write_rows
from report import csv_rows
from compare_templates import cases,STAGES
from margin_train import FOLDER, config, trained, RADII
from template_pgd import evaluate
from template_bank import SIZE
from advpur.research.diffpure.aspect_discrimination import templates as t
from advpur.common.attacks import pgd

BANKS = ("angle","pixels_kpp","texture_balanced")
DEST = OUT/"margin_check"


def run():
    init("cpu",.1)
    torch.set_num_threads(6)
    spec = source()
    archive = read(DOC/"margin_protocol.json")
    if archive["config"]!=config(spec):
        raise ValueError("Changed settings")
    cfg = dict(norm="linf",epsilon=8/255,step_size=2/255,steps=20,restarts=2,eot=1,random_start=True)
    key = dict(settings=archive["hashes"],attack=cfg,
               code={p.name:file_hash(p) for p in (Path(__file__),Path(pgd.__file__),
                           Path(__file__).with_name("template_pgd.py"))})
    prior = csv_rows(DOC/"margin_status.csv")
    rows,curves,images,validation = [],[],[],[]
    for stage in STAGES:
        data,groups = cases(spec,stage)
        ids,y = data["ids"],data["y"]
        x = data["raw"]
        source_rows = [r for r in prior if r["stage"]==stage]
        if [r["sample"] for r in source_rows]!=ids:
            raise ValueError("Changed sample order")
        pixels = t.to_pixels(x,SIZE)
        for bank in BANKS:
            for radius in RADII:
                name = f"{bank}_{radius}"
                path = DEST/stage/(name+".pt")
                digest = file_hash(FOLDER/(name+".pt"))
                if digest!=archive["hashes"][name]:
                    raise ValueError("Stale weight")
                tag = [json_hash(key),name,stage,json_hash(ids)]
                w = trained(spec,bank,radius)
                net = t.TemplateClassifier(w)
                if not valid(path,tag):
                    results = evaluate(net,x,y,cfg)
                    save(path,results,tag)
                record = load(path,tag)
                statuses = np.array([r[name] for r in source_rows])
                cert = statuses=="R"
                hits = {k:(v==y).numpy() for k,v in record["preds"].items()}
                hits["joint"] = np.logical_and.reduce(list(hits.values()))
                if not np.array_equal(hits["clean"],statuses!="C") or (cert&~hits["joint"]).any():
                    raise ValueError("Certificate and PGD disagree")
                validation.append(dict(stage=stage,bank=name,seconds=record["seconds"],**record["check"]))
                for sub,m in groups:
                    rows.append(dict(stage=stage,bank=name,subset=sub,n=int(m.sum()),
                                     **{k:int(v[m].sum()) for k,v in hits.items()},
                                     verified=int(cert[m].sum()),missed=int((hits["joint"][m]&~cert[m]).sum())))
                if stage in ("test","vv"):
                    for i,s in enumerate(ids):
                        images.append(dict(stage=stage,bank=name,sample=s,label=int(y[i]),status=statuses[i],
                                           **{k:int(v[i]) for k,v in record["preds"].items()},
                                           linf=max(float(v[i]) for v in record["linf"].values())))
                _,margins,_ = t.integer_margins(pixels,y,w,(0,2,4,6,8,10,12,16))
                previous = np.ones(len(y),dtype=bool)
                for r,v in margins.items():
                    lower = t.certified(v).numpy()
                    if (lower & ~previous).any() or (r==8 and (lower&~cert).any()):
                        raise ValueError("Invalid radius curve")
                    previous = lower
                    for subset,m in groups:
                        curves.append(dict(stage=stage,bank=name,subset=subset,radius=r,n=int(m.sum()),
                                           conservative=int(lower[m].sum())))
                print(stage,name,int(hits["joint"].sum()),int(cert.sum()),record["seconds"],flush=True)
    for name,items in (("pgd",rows),("curve",curves),("pgd_images",images),("gradient",validation)):
        write_rows(DOC/f"margin_{name}.csv",items)
    atomic_json(DOC/"margin_pgd_protocol.json",key)


if __name__=="__main__":
    run()
