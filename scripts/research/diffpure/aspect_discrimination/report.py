"""Verify train/val/test identity and summarize paired differences at the image level."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict

import numpy as np
import torch

from paths import DOC,OUT,source,read,file_hash,json_hash,atomic_json
from data import load,write_rows
from models import SEEDS,MODES,protocol
from systems import methods


def csv_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_digest(name,spec):
    if name=="ddim":
        return spec["classifier"]["sha256"]
    prefix = name.split("_",1)[0]
    root = prefix if prefix in ("extra","replica","feature","tune") else "models"
    return file_hash(OUT/root/(name+".pt"))


def fixed_scores(spec,stage,names):
    folder = OUT/"fixed"/stage
    meta = read(folder/"protocol.json")
    ids = meta["ids"]
    labels = np.asarray(meta["labels"])
    if meta["source"]!=json_hash(spec) or len(set(ids))!=len(ids) or len(ids)!=len(labels):
        raise ValueError("Changed fixed protocol")
    scores = {}
    for name in names:
        key = [json_hash(meta),name,model_digest(name,spec)]
        data = load(folder/f"{name}.pt",key)
        if data["name"]!=name:
            raise ValueError("Name mismatch")
        group = {k:{field:v.numpy() for field,v in item.items()} for k,item in data["scores"].items()}
        for info in group.values():
            if (len(info["pred"])!=len(ids) or (info["pred"]<0).any() or (info["pred"]>9).any()
                    or not all(np.isfinite(v).all() for v in info.values())):
                raise ValueError(f"Invalid {name} results")
        scores[name]=group
    return ids,labels,scores


def interval(values, seed=29103, n=5000):
    """Bootstrap means, counting ties to avoid expanding samples x iterations."""
    unique,count = np.unique(values,return_counts=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(values),count/count.sum(),size=n)
    means = (draws*unique[None]).sum(1)*100/len(values)
    return [round(float(x),4) for x in np.quantile(means,[.025,.975])]


def contrast(values, ref):
    # A chip, not an observation x training seed, is a resampling unit.
    change = np.asarray(values,dtype=float)-np.asarray(ref,dtype=float)
    if change.ndim==1:
        change=change[None]
    delta = change.mean(axis=0)
    low,high = interval(delta)
    return dict(n=len(delta),delta_pp=round(100*float(delta.mean()),4),low=low,high=high,
                saved=round(float((change>0).sum(1).mean()),3),harmed=round(float((change<0).sum(1).mean()),3))


def group_name(name):
    return name if name=="ddim" else name.rsplit("_",1)[0]


def main_routes(stage):
    if stage=="val":
        return ["clean","old","current"]
    if stage=="transfer":
        return ["clean","res8_pgd","res8_autoattack","res4_pgd","res4_autoattack","mob8_pgd","mob8_autoattack"]
    return ["clean","pgd"] if stage=="vv" else ["clean","pgd","aa"]


def metrics(spec,stage,names,rows,avg,contrasts,per_class,series,sector):
    ids,y,results = fixed_scores(spec,stage,names)
    if stage=="test" and ids!=spec["ids"]["test"]:
        raise ValueError("Different test order")
    meta={r["sample"]:r for r in csv_rows(DOC/("vv_angles.csv" if stage=="vv" else "soc_angles.csv"))}
    if any(int(meta[s]["label"])!=v for s,v in zip(ids,y)):
        raise ValueError("Incorrect labels")
    angles = np.array([float(meta[s]["az"]) for s in ids])
    sectors = (angles//30).astype(int)
    groups = defaultdict(list)
    hits = {}
    routes = list(results["ddim"])
    relevant = main_routes(stage)
    for name,rec in results.items():
        groups[group_name(name)].append(name)
        for route in routes:
            hits[name,route] = rec[route]["pred"]==y
        if stage!="transfer":
            hits[name,"joint"] = np.logical_and.reduce([hits[name,r] for r in relevant])
    if stage!="transfer":
        routes.append("joint")
    subsets = [(cls,y==i) for i,cls in enumerate(spec["classifier"]["classes"]) if (y==i).any()]
    if stage=="vv":
        serial = np.array([meta[s]["serial"] for s in ids])
        subsets.extend(("serial_"+s,serial==s) for s in sorted(set(serial)))
        subsets.extend((f"dep_{d}_{cls}",(y==i)&np.array([int(float(meta[s]["depression"]))==d for s in ids]))
                       for d in (15,17) for i,cls in enumerate(spec["classifier"]["classes"]) if (y==i).any())
    for route in routes:
        base = hits["ddim",route]
        stats = {}
        for key,items in groups.items():
            rounds = np.array([hits[name,route] for name in items],dtype=int)
            stats[key]=rounds
            if key!="ddim" and len(items)!=len(SEEDS):
                raise ValueError(f"Missing training seeds for {key}")
            acc = rounds.mean(1)*100
            edit = "" if route=="joint" else round(float(np.mean([results[n][route]["edit"].mean() for n in items])),5)
            avg.append(dict(stage=stage,method=key,route=route,accuracy=round(float(acc.mean()),4),
                            seed_sd=round(float(acc.std(ddof=1)),4) if len(acc)>1 else "",
                            edit=edit,**contrast(rounds,base)))
            for name,values in zip(items,rounds):
                rows.append(dict(stage=stage,method=name,route=route,n=len(y),correct=int(values.sum()),
                                 accuracy=round(100*float(values.mean()),4),saved=int((values>base).sum()),
                                 harmed=int((values<base).sum())))
            if stage in ("test","vv") and route in relevant+["joint","raw"]:
                for sub,mask in subsets:
                    tank = gap = ""
                    if route!="joint":
                        tank = round(float(np.mean([(results[n][route]["pred"][mask]==7).sum() for n in items])),4)
                        gap = round(float(np.mean([results[n][route]["gap"][mask].mean() for n in items])),5)
                    per_class.append(dict(stage=stage,method=key,route=route,subset=sub,n=int(mask.sum()),
                                          accuracy=round(100*float(rounds[:,mask].mean()),4),t72=tank,bmp_minus_t72=gap))
        if route in relevant+["joint","raw"]:
            for kind in ("image","clf"):
                for a,b in (("near","same"),("near_free","same_free"),("near","near_free"),
                            ("near","ce"),("near","self"),("near","supcon"),("ce","clean"),("clean","raw")):
                    first,second = kind+"_"+a,kind+"_"+b
                    if first not in stats or second not in stats:
                        continue
                    v,w = stats[first],stats[second]
                    change = (v-w).mean(1)*100
                    contrasts.append(dict(stage=stage,route=route,method=first,ref=second,**contrast(v,w),
                                     **{f"diff_{s}":round(float(d),4) for s,d in zip(SEEDS,change)}))
                    if stage=="test" and a=="near" and b=="same":
                        for sect in range(12):
                            mask = sectors==sect
                            sector.append(dict(method=first,ref=second,route=route,degree_min=30*sect,n=int(mask.sum()),
                                           delta_pp=round(float((v[:,mask]-w[:,mask]).mean()*100),4)))
    if stage in ("test","vv","mobile"):
        for i,sid in enumerate(ids):
            for r in relevant:
                series[stage].append(dict(sample=sid,label=int(y[i]),route=r,
                                          **{n:int(v[r]["pred"][i]) for n,v in results.items()}))


def training(spec):
    cfg = protocol(spec)
    desc = read(OUT/"models/protocol.json")
    if cfg!=desc:
        raise ValueError("Changed model settings")
    logs,all_pairs,hashes = [],[],{}
    for name in methods(spec)[1:]:
        path = OUT/"models"/(name+".pt")
        payload = load(path,[json_hash(cfg),name])
        hashes[name]=file_hash(path)
        if len(payload["history"])!=cfg["epochs"]:
            raise ValueError("Incomplete training run")
        for row in payload["history"]:
            logs.append(dict(**row,seconds=payload["seconds"],**{"val_"+k:v for k,v in payload["validation"].items()}))
    for seed in SEEDS:
        all_pairs.extend(csv_rows(OUT/f"pairing_{seed}.csv"))
    write_rows(DOC/"training.csv",logs)
    write_rows(DOC/"pairs.csv",all_pairs)
    return hashes


def report(stages):
    spec = source()
    names = methods(spec)
    hashes=training(spec)
    rows,avg,contrasts,per_class,sector = [],[],[],[],[]
    series = defaultdict(list)
    for stage in stages:
        included = [n for n in names if stage!="mobile" or n=="ddim" or n.startswith("image_")]
        metrics(spec,stage,included,rows,avg,contrasts,per_class,series,sector)
        print(stage,len(included),flush=True)
    for path,items in (("fixed_by_seed",rows),("fixed",avg),("paired",contrasts),
                       ("by_class",per_class),("by_angle",sector)):
        if items:
            write_rows(DOC/f"{path}.csv",items)
    for stage,items in series.items():
        write_rows(DOC/f"pred_{stage}.csv",items)
    desc = dict(study="MSTAR SOC SAR adaptation",source=json_hash(spec),
                classifier=spec["classifier"]["sha256"],ema=spec["model"]["sha256"],
                version=spec["config"]["dataset"]["version"],splits=spec["splits"],
                dataset_manifest=spec["config"]["resources"]["manifest_sha256"],
                sampling=spec["config"]["purification"],classes=spec["classifier"]["classes"],
                attacks=spec["config"]["attacks"],cache=spec["cache"]["run_id"],
                training=protocol(spec),hashes=hashes,catalog=read(OUT/"catalog.json"),
                vv=read(OUT/"vv_catalog.json"),bootstrap=dict(unit="chip",draws=5000,seed=29103),
                e1=read(OUT/"e1/protocol.json"),torch=spec["torch"],gpu=spec["gpu"])
    for stage in ("train","val"):
        desc[stage] = {k:v for k,v in read(OUT/f"cache/{stage}/protocol.json").items() if k!="ids"}
    if (OUT/"vv/protocol.json").exists():
        desc["vv_protocol"] = read(OUT/"vv/protocol.json")
    atomic_json(DOC/"protocol.json",desc)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stages",nargs="+",default=["test","val","repeat","transfer","mobile","vv"])
    report(p.parse_args().stages)
