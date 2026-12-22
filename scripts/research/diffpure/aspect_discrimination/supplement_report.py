"""Audit feature-only training and matched continuation results on fixed inputs."""
from __future__ import annotations
import argparse
import math

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, file_hash, json_hash, read, source
from data import load, write_rows
from models import SEEDS, EPOCHS
from report import contrast, csv_rows, fixed_scores, main_routes
import adversarial_tune as tune
import feature_only as feature


def setup(run,spec):
    if run=="feature":
        groups = {f"feature_{l}_{m}":[f"feature_image_{l}_{m}_{s}" for s in SEEDS]
                  for l in feature.MARGINS for m in feature.MODES}
        pairs = []
        for layer in feature.MARGINS:
            key = "feature_"+layer+"_"
            pairs.extend([(key+"near",key+"same"),(key+"near",key+"self"),(key+"same",key+"self")])
            for mode in ("near","same"):
                base = "image_"+mode if layer=="l4" else "extra_image_"+mode+"_spatial"
                groups[base] = [f"{base}_{s}" for s in SEEDS]
                pairs.append((key+mode,base))
        return feature.ROOT,feature.config(spec),groups,pairs
    kind = run.split("_")[1]
    groups = {n.rsplit("_",1)[0]:[n] for n in tune.names(kind)}
    pairs = []
    for mode in tune.MODES:
        base = f"{kind}_{mode}"
        groups[base] = [base+f"_{tune.SEED}"]
        a,b = [f"tune_{kind}_{t}_{mode}" for t in ("chain","bare")]
        pairs.extend([(a,b),(a,base),(b,base)])
    for source_name in tune.SOURCES:
        key = f"tune_{kind}_{source_name}_"
        pairs.extend([(key+"near",key+"same"),(key+"near",key+"ce"),(key+"same",key+"ce")])
    return tune.ROOT/kind,tune.config(spec,kind),groups,pairs


def verify_train(run,folder,cfg):
    key = json_hash(cfg)
    if read(folder/"protocol.json")!=cfg or read(folder/"complete.json")["protocol"]!=key:
        raise ValueError("Incomplete training")
    hashes,rows,summary = {},[],[]
    n = len(read(OUT/"cache/train/protocol.json")["ids"])
    if run!="feature":
        indices = tune.plan(n,cfg)
        if sorted(torch.cat(indices).tolist())!=list(range(n)):
            raise ValueError("Repeated training chips")
    for name in cfg["names"]:
        path = (feature.ROOT if run=="feature" else tune.ROOT)/(name+".pt")
        state = load(path,[key,name])
        hashes[name] = file_hash(path)
        if run=="feature":
            if len(state["loss"])!=EPOCHS or not np.isfinite(state["loss"]).all():
                raise ValueError("Invalid objective")
            rows.extend(dict(method=name,epoch=j+1,loss=value) for j,value in enumerate(state["loss"]))
            seconds = state["seconds"]
        else:
            logs = state["logs"]
            if (len(logs)!=len(indices) or sum(r["n"] for r in logs)!=n
                    or [r["indices"] for r in logs]!=[json_hash(idx.tolist()) for idx in indices]):
                raise ValueError("Incomplete or unequal sample order")
            for j,r in enumerate(logs):
                if (r["method"]!=name or r["batch"]!=j or r["n"]!=len(indices[j])
                        or not 0<=r["linf"]<=cfg["inner"]["epsilon"]+2e-6
                        or not math.isfinite(r["loss"]) or not 0<r["grad"]<float("inf")):
                    raise ValueError("Invalid continuation")
            rows.extend(logs)
            seconds = round(sum(r["seconds"] for r in logs),2)
        summary.append(dict(method=name,seconds=seconds,**state["validation"]))
    write_rows(DOC/f"{run}_training.csv",rows)
    write_rows(DOC/f"{run}_val.csv",summary)
    atomic_json(DOC/f"{run}_protocol.json",dict(config=cfg,hashes=hashes,
                pairs=csv_rows(folder/"pairs.csv") if run!="feature" else None))


def summarize(run):
    spec = source()
    folder,cfg,groups,pairs = setup(run,spec)
    verify_train(run,folder,cfg)
    names = ["ddim",*[n for g in groups.values() for n in g]]
    metrics,deltas,per_chip,individual = [],[],[],[]
    stages = ["test","repeat","vv"]
    if run!="tune_clf":
        stages.append("mobile")
    for stage in stages:
        ids,y,scores = fixed_scores(spec,stage,names)
        angles = csv_rows(DOC/("vv_angles.csv" if stage=="vv" else "soc_angles.csv"))
        truth = {r["sample"]:int(r["label"]) for r in angles if r["split"] in ("vv","test")}
        if [truth[s] for s in ids]!=y.tolist():
            raise ValueError("Held-out labels changed")
        if stage=="test" and ids!=spec["ids"]["test"]:
            raise ValueError("SOC test order changed")
        routes = main_routes(stage)
        hits = {n:{r:scores[n][r]["pred"]==y for r in routes} for n in names}
        for n in names:
            hits[n]["joint"] = np.logical_and.reduce([hits[n][r] for r in routes])
        for r in routes+["joint"]:
            if r!="joint" and stage!="mobile":
                per_chip.extend(dict(stage=stage,sample=sid,label=int(y[i]),route=r,
                                    **{n:int(scores[n][r]["pred"][i]) for n in cfg["names"]})
                                for i,sid in enumerate(ids))
            if r!="joint":
                for n in cfg["names"]:
                    if scores[n][r]["peak"].max()>8.0001:
                        raise ValueError("Edit exceeds cap")
            arrays = {k:np.stack([hits[n][r] for n in g]) for k,g in groups.items()}
            for n in names:
                individual.append(dict(stage=stage,route=r,method=n,n=len(y),correct=int(hits[n][r].sum())))
            for sub,m in [("all",np.ones(len(y),bool)),("BMP2",y==1),("T72",y==7)]:
                spec_row = dict(stage=stage,route=r,subset=sub)
                for group,v in arrays.items():
                    edit = "" if r=="joint" else round(float(np.mean([
                        scores[n][r]["edit"][m].mean() for n in groups[group]])),5)
                    metrics.append(dict(**spec_row,method=group,seeds=len(v),edit=edit,
                                        accuracy=round(float(v[:,m].mean()*100),4),
                                        **contrast(v[:,m],hits["ddim"][r][m])))
                for a,b in pairs:
                    v,w = arrays[a][:,m],arrays[b][:,m]
                    change = (v.astype(float)-w.astype(float)).mean(1)
                    deltas.append(dict(**spec_row,method=a,ref=b,seeds=len(v),
                                       positive=int((change>0).sum()),**contrast(v,w)))
    for k,v in (("fixed",metrics),("paired",deltas),("individual",individual),("pred",per_chip)):
        write_rows(DOC/f"{run}_{k}.csv",v)
    for r in deltas:
        if r["stage"]=="test" and r["subset"]=="all" and r["route"]=="pgd":
            print(*(r[k] for k in ("method","ref","delta_pp","low","high","positive")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",choices=("feature","tune_image","tune_clf"))
    summarize(p.parse_args().run)
