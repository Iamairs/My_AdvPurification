"""Use the observed image for template lookup; keep the DDIM and ResNet frozen."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import (DOC,OUT,atomic_json,classifier,file_hash,init,json_hash,read,source,write_once)
from data import dev_data,load,save,since,valid,write_rows
from fixed import scenarios
from report import contrast,fixed_scores
from fit import get_records
from template_bank import ROOT,protocol
from appearance_controls import OUTDIR,MODES,settings
from compare_templates import load_bank
from advpur.research.diffpure.aspect_discrimination import reference as ref

FOLDER = OUT/"reference"
BANKS = ("angle","pixels_kpp","texture_balanced","shuffle_2901","mean")
GAINS = (.1,.25,.5)
WINDOWS = (1,5)
TEMP = .1


def config(spec):
    return dict(source=json_hash(protocol(spec)),groups=json_hash(settings(spec)),banks=list(BANKS),
                candidate_gain=list(GAINS),windows=list(WINDOWS),temperature=TEMP,cap=8/255,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(ref.__file__))})


def pack_training(spec,cfg):
    data = dev_data(spec,"train")
    records = get_records()
    if data["ids"]!=[r["sample"] for r in records] or data["y"].tolist()!=[r["label"] for r in records]:
        raise ValueError("Invalid retrieval bank")
    for bank in BANKS:
        w = load_bank(spec,bank)
        folder,tag = (OUTDIR,settings(spec)) if bank in MODES else (ROOT,protocol(spec))
        part = load(folder/(bank+".pt"),[json_hash(tag),bank])["membership"]
        images = ref.mean_images(data["raw"],data["y"],part,w.shape[1])
        path = FOLDER/(bank+".pt")
        key = [json_hash(cfg),bank]
        if valid(path,key):
            previous = load(path,key)
            if not torch.equal(previous["weights"],w) or not torch.equal(previous["images"],images):
                raise ValueError("Changed images or components")
        else:
            save(path,dict(weights=w,images=images),key)


def restore(mode,spec,device,best=None):
    bank = "angle" if mode=="observed" else mode
    if bank not in BANKS:
        raise ValueError(bank)
    cfg = config(spec)
    if best is None:
        chosen = read(FOLDER/"selection.json")
        if chosen["source"]!=json_hash(cfg):
            raise ValueError("Stale selection")
        best = chosen["best"]
    path = FOLDER/(bank+".pt")
    payload = load(path,[json_hash(cfg),bank])
    net = ref.Restore(**payload,temperature=TEMP,gain=best["gain"],window=best["window"],
                      observed=mode=="observed")
    return net.eval().to(device),json_hash([json_hash(cfg),mode,file_hash(path),best])


@torch.no_grad()
def score(base,net,data,device,stage):
    routes = {"clean":"raw","pgd":"raw_pgd","aa":"raw_aa"}
    if stage=="vv":
        routes.pop("aa")
    if stage=="val":
        routes = {"clean":"raw","current":"raw_current","old":"raw_old"}
    stats = {}
    for r,raw in routes.items():
        rows = []
        for a,b,c in zip(data[raw].split(64),data[r].split(64),data["raw"].split(64)):
            x,z,clean = a.to(device),b.to(device),c.to(device)
            edited = net(x,z)
            logits = base(edited)
            delta = (edited-z).flatten(1)*255
            error = (edited-clean).flatten(1)*255
            rows.append(torch.stack((logits.argmax(1),delta.square().mean(1).sqrt(),delta.abs().amax(1),
                                     error.square().mean(1).sqrt()),dim=1).cpu())
        v = torch.cat(rows)
        if not torch.isfinite(v).all() or v[:,2].max()>8.0001:
            raise ValueError("Invalid reference edit")
        stats[r] = dict(pred=v[:,0].long().numpy(),edit=v[:,1].numpy(),peak=v[:,2].numpy(),error=v[:,3].numpy())
    return stats


def run(device):
    init(device,.09)
    spec = source()
    cfg = config(spec)
    write_once(FOLDER/"protocol.json",cfg)
    pack_training(spec,cfg)
    base = classifier(spec,device)
    start = time.monotonic()
    validation = []
    val = scenarios(spec,"val")
    for gain in GAINS:
        for window in WINDOWS:
            best = dict(gain=gain,window=window)
            net = restore("angle",spec,device,best)[0]
            measured = score(base,net,val,device,"val")
            hits = {r:v["pred"]==val["y"].numpy() for r,v in measured.items()}
            row = dict(**best,n=len(val["y"]),**{r:int(v.sum()) for r,v in hits.items()},
                       joint=int(np.logical_and.reduce(list(hits.values())).sum()),
                       edit=float(np.mean([v["edit"] for v in measured.values()])))
            validation.append(row)
            print("val",row,flush=True)
    best = max(validation,key=lambda r:(r["joint"],r["clean"],-r["edit"]))
    choice = dict(source=json_hash(cfg),best=best)
    write_once(FOLDER/"selection.json",choice)
    write_rows(DOC/"reference_selection.csv",validation)
    rows,diffs,images,hashes = [],[],[],{}
    for stage in ("test","repeat","vv"):
        data = scenarios(spec,stage)
        ids,y,fixed = fixed_scores(spec,stage,["ddim"])
        if ids!=data["ids"] or not np.array_equal(y,data["y"].numpy()):
            raise ValueError("Wrong sample pairing")
        scores = {}
        for name in (*BANKS,"observed"):
            net,sha = restore(name,spec,device)
            hashes[name] = sha
            scores[name] = score(base,net,data,device,stage)
        routes = list(scores["angle"])
        hits = {r:{n:v[r]["pred"]==y for n,v in scores.items()} for r in routes}
        for route in routes:
            hits[route]["ddim"] = fixed["ddim"][route]["pred"]==y
            for i,sid in enumerate(ids):
                images.append(dict(stage=stage,route=route,sample=sid,label=int(y[i]),
                                   **{n:int(v[route]["pred"][i]) for n,v in scores.items()}))
        hits["joint"] = {n:np.logical_and.reduce([hits[r][n] for r in routes]) for n in hits["clean"]}
        for route,h in hits.items():
            for sub,m in (("all",np.ones(len(y),bool)),("BMP2",y==1),("T72",y==7)):
                common = dict(stage=stage,route=route,subset=sub)
                for name,v in h.items():
                    skip = name=="ddim" or route=="joint"
                    item = {} if skip else scores[name][route]
                    rows.append(dict(**common,method=name,accuracy=round(float(v[m].mean()*100),4),
                                     edit="" if skip else float(item["edit"][m].mean()),
                                     error="" if skip else float(item["error"][m].mean()),
                                     **contrast(v[m],h["ddim"][m])))
                    if name!="angle":
                        diffs.append(dict(**common,method="angle",ref=name,**contrast(h["angle"][m],v[m])))
            print(stage,route,{n:int(a.sum()) for n,a in h.items()},since(start),flush=True)
    write_rows(DOC/"reference_fixed.csv",rows)
    write_rows(DOC/"reference_paired.csv",diffs)
    write_rows(DOC/"reference_pred.csv",images)
    atomic_json(DOC/"reference_protocol.json",dict(config=cfg,choice=choice,hashes=hashes))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
