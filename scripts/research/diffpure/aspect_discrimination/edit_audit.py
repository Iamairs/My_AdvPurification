"""Localize bounded image edits and separate spatial structure from the mean update."""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,classifier,file_hash,init,json_hash,source
from data import dev_data,evaluation,since,load,save,valid,write_rows
from report import csv_rows,contrast,fixed_scores
from systems import resolve_system
from reference_eval import restore

NAMES = ("image_near_8101","image_same_8101","reference_angle")
FOLDER = OUT/"edit"
BATCH = 48


def center_mask():
    coord = torch.arange(128)-63.5
    r = torch.maximum(coord[None,:].abs(),coord[:,None].abs())
    # A 40 x 40 center, tapering to zero at the outer edge of a 56 x 56 square.
    return (.5+.5*torch.cos(math.pi*((r-20)/8).clamp(0,1)))[None,None]


def modifications(z,edited,average):
    delta = edited-z
    inside = center_mask()*delta
    outside = delta-inside
    a = inside.flatten(1).norm(dim=1)
    b = outside.flatten(1).norm(dim=1)
    matched = torch.minimum(a,b)
    fraction = inside.square().flatten(1).sum(1)/delta.square().flatten(1).sum(1).clamp_min(1e-12)
    scale = lambda x:(matched/x.clamp_min(1e-12))[:,None,None,None]
    updates = dict(full=delta,center=inside,outer=outside,
                   matched_center=inside*scale(a),matched_outer=outside*scale(b),
                   shifted=delta.roll((32,-32),(-2,-1)),constant=average.expand_as(delta))
    torch.testing.assert_close(updates["matched_center"].flatten(1).norm(dim=1),
                               updates["matched_outer"].flatten(1).norm(dim=1),atol=1e-5,rtol=1e-5)
    return {k:(z+u).clamp(0,1) for k,u in updates.items()},fraction


def model(spec,base,name):
    if name.startswith("reference"):
        net,digest = restore("angle",spec,"cpu")
        return net,digest
    _,adapter,digest = resolve_system(name,spec,base,"cpu")
    return lambda x,z:adapter(z),digest


@torch.no_grad()
def classify(base,v,z,truth):
    predictions = torch.cat([base(x).argmax(1) for x in v.split(BATCH)])
    rms = ((v-z)*255).flatten(1).square().mean(1).sqrt()
    peak = ((v-z)*255).flatten(1).abs().amax(1)
    errors = ((v-truth)*255).flatten(1).square().mean(1).sqrt()
    if not torch.isfinite(errors).all() or peak.max()>8.0001:
        raise ValueError("Invalid edit")
    return dict(pred=predictions,rms=rms,error=errors,peak=peak)


@torch.no_grad()
def run():
    init("cpu",.1)
    torch.set_num_threads(5)
    spec = source()
    val = evaluation(spec)
    tr = dev_data(spec,"train")
    base = classifier(spec,"cpu")
    ids,y,original = fixed_scores(spec,"test",["ddim",*NAMES[:2]])
    table = csv_rows(DOC/"reference_pred.csv")
    if ids!=val["ids"] or not np.array_equal(val["y"].numpy(),y) or set(ids)&set(tr["ids"]):
        raise ValueError("Wrong split")
    cfg = dict(source=json_hash(spec),device="cpu",batch=BATCH,seed=8101,
               code=file_hash(Path(__file__)),ids=json_hash(ids),train=json_hash(tr["ids"]))
    summary,observed,checks,paired = [],[],[],[]
    clock = time.monotonic()
    for route,query,train_route,train_q in (("pgd","raw_pgd","current","raw_current"),
                                            ("clean","raw","clean","raw")):
        z = val[route]
        baseline = classify(base,z,z,val["raw"])
        baseline_hits = baseline["pred"].numpy()==y
        checks.append(dict(route=route,method="ddim",
                           mismatch=int((baseline["pred"].numpy()!=original["ddim"][route]["pred"]).sum())))
        for name in NAMES:
            net,digest = model(spec,base,name)
            path = FOLDER/f"{route}_{name}.pt"
            tag = [json_hash(cfg),name,route,digest]
            if not valid(path,tag):
                def edit(pack,xkey,zkey):
                    return torch.cat([net(a,b) for a,b in zip(pack[xkey].split(BATCH),pack[zkey].split(BATCH))])
                train_delta = edit(tr,train_q,train_route)-tr[train_route]
                average = train_delta.double().mean(0,keepdim=True).float()
                del train_delta
                edited = edit(val,query,route)
                versions,fraction = modifications(z,edited,average)
                measurements = {}
                for mode,v in versions.items():
                    measurements[mode] = classify(base,v,z,val["raw"])
                    print(route,name,mode,since(clock),flush=True)
                save(path,dict(scores=measurements,fraction=fraction),tag)
                del versions,measurements,edited
            record = load(path,tag)
            scores = record["scores"]
            if name in original:
                ref = original[name][route]["pred"]
            else:
                rr = [r for r in table if r["stage"]=="test" and r["route"]==route]
                if ids!=[r["sample"] for r in rr]:
                    raise ValueError("Unmatched reference IDs")
                ref = np.array([int(r["angle"]) for r in rr])
            checks.append(dict(route=route,method=name,mismatch=int((scores["full"]["pred"].numpy()!=ref).sum())))
            hx = {k:v["pred"].numpy()==y for k,v in scores.items()}
            for subset,m in (("all",np.ones(len(y),bool)),("BMP2",y==1),("T72",y==7)):
                for kind,rec in dict(baseline=baseline,**scores).items():
                    hit = rec["pred"].numpy()==y
                    summary.append(dict(method=name,route=route,subset=subset,edit=kind,
                        accuracy=round(100*float(hit[m].mean()),4),rms=float(rec["rms"].numpy()[m].mean()),
                        error=float(rec["error"].numpy()[m].mean()),
                        center_energy=float(record["fraction"].numpy()[m].mean()),
                        **contrast(hit[m],baseline_hits[m])))
                for a,b in (("full","constant"),("full","shifted"),("matched_center","matched_outer")):
                    paired.append(dict(method=name,route=route,subset=subset,edit=a,ref=b,
                                       **contrast(hx[a][m],hx[b][m])))
            for j,sid in enumerate(ids):
                observed.append(dict(method=name,route=route,sample=sid,label=int(y[j]),ddim=int(baseline["pred"][j]),
                                     **{k:int(v["pred"][j]) for k,v in scores.items()},
                                     center_energy=float(record["fraction"][j])))
    write_rows(DOC/"edit_measurements.csv",summary)
    write_rows(DOC/"edit_images.csv",observed)
    write_rows(DOC/"edit_paired.csv",paired)
    atomic_json(DOC/"edit_protocol.json",dict(config=cfg,seconds=since(clock),cuda_replay=checks))
    print(checks)


if __name__=="__main__":
    run()
