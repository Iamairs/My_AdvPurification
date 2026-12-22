"""Verify full-chain records against the source chips, models, budgets and cohort."""
from __future__ import annotations
import argparse
from math import comb

import numpy as np
import torch

from paths import BASE, DOC, OUT, atomic_json, classifier, init, json_hash, read, source
from data import load, write_rows
import adaptive
from systems import chain_for
from report import contrast


def matched(a,b):
    """Image-paired differences, plus exact two-sided McNemar on discordant IDs."""
    a,b = np.asarray(a,bool),np.asarray(b,bool)
    if a.shape != b.shape or a.ndim != 1 or len(a)==0:
        raise ValueError("Mismatched paired observations")
    result = contrast(a,b)
    n = int(result["saved"]+result["harmed"])
    x = int(min(result["saved"],result["harmed"]))
    p = min(1.,2*sum(comb(n,i) for i in range(x+1))/(2**n))
    return dict(**result,discordant=n,exact_p=round(p,8))


def verify_batch(rec,raw,y,samples,budget):
    if rec["ids"]!=samples or not torch.equal(rec["y"],y):
        raise ValueError("Chip alignment mismatch")
    adv = rec["adv"]
    if (adv.shape!=raw.shape or not torch.isfinite(adv).all()
            or adv.min()<0 or adv.max()>1):
        raise ValueError("Invalid input range")
    actual = (adv-raw).abs().flatten(1).amax(1)
    if actual.max()>budget+2e-6 or not torch.equal(actual,rec["linf"]):
        raise ValueError("Actual perturbation outside claimed budget")
    g = rec["grad"]
    if g.shape!=y.shape or not torch.isfinite(g).all() or not (g>0).all():
        raise ValueError("Nonpositive or nonfinite input gradient")
    if set(rec["pred"])!={"clean","pgd","aa","adaptive"}:
        raise ValueError("Missing decision")
    for v in rec["pred"].values():
        if v.dtype!=torch.long or v.shape!=y.shape or v.min()<0 or v.max()>=10:
            raise ValueError("Invalid prediction")


def check_cohort(spec, cfg, data, ids):
    excluded = set(spec["ids"]["test"][:200]) | set(read(BASE/"transfer/protocol.json")["ids"])
    phases = [cfg[k] for k in ("check","search","decision")]
    if len(excluded)!=400 or excluded.intersection(ids) or len(set(ids))!=len(ids):
        raise ValueError("Cohort overlap")
    if len(set(v+j for v in phases for j in range(0,len(ids),cfg["batch"])))!=3*len(range(0,len(ids),cfg["batch"])):
        raise ValueError("Repeated seed")
    for key in ("raw_pgd","raw_aa"):
        v = data[key]
        if (not torch.isfinite(v).all() or v.min()<0 or v.max()>1
                or (v-data["raw"]).abs().max()>cfg["config"]["epsilon"]+2e-6):
            raise ValueError("Invalid fixed inputs")


def gather(root,name,digest,cfg,data,ids):
    folder = root/name
    complete = read(folder/"complete.json")
    key = [json_hash(cfg),name,digest]
    if complete["key"]!=key:
        raise ValueError(f"Model or protocol changed for {name}")
    parts = []
    for j in range(0,len(ids),cfg["batch"]):
        r = load(folder/f"{j:03d}.pt",[*key,j])
        sl = slice(j,j+cfg["batch"])
        verify_batch(r,data["raw"][sl],data["y"][sl],ids[sl],cfg["config"]["epsilon"])
        parts.append(r)
    preds = {k:torch.cat([r["pred"][k] for r in parts]) for k in parts[0]["pred"]}
    hits = {k:(v==data["y"]).numpy() for k,v in preds.items()}
    if {k:int(v.sum()) for k,v in hits.items()}!=complete["counts"]:
        raise ValueError("Inconsistent completed counts")
    details = {k:torch.cat([r[k] for r in parts]) for k in ("grad","linf","adv")}
    details.update(peak=max(r["peak"] for r in parts),seconds=round(sum(r["seconds"] for r in parts),2))
    if abs(details["seconds"]-complete["seconds"])>1e-4:
        raise ValueError("Inconsistent timings")
    return preds,hits,details


def compare(groups):
    rows = []
    for a in groups:
        for b in groups:
            if a==b:
                continue
            for route in groups[a]:
                rows.append(dict(method=a,ref=b,route=route,**matched(groups[a][route],groups[b][route])))
    return rows


def setup(args):
    init("cpu",.1)
    spec = source()
    data,ids = adaptive.cohort(spec,args.count)
    cfg = adaptive.protocol(spec,args,ids)
    tag = f"adaptive_{args.loss}_eot{args.eot}_n{args.count}_b{args.batch}"
    root = OUT/tag
    if cfg!=read(root/"protocol.json"):
        raise ValueError("Changed adaptive settings")
    check_cohort(spec,cfg,data,ids)
    return spec,data,ids,cfg,root


def run(args,prepare=setup):
    spec,data,ids,cfg,root = prepare(args)
    base = classifier(spec,"cpu")
    by_class,summary,observations,groups,hashes = [],[],[],{},{}
    for name in args.methods:
        if name in groups:
            raise ValueError("Duplicate method")
        digest = chain_for(name,spec,None,base,"cpu")[1]
        hashes[name] = digest
        pred,hits,info = gather(root,name,digest,cfg,data,ids)
        groups[name] = hits
        hits["fixed_joint"] = hits["pgd"] & hits["aa"] & hits["clean"]
        hits["all_joint"] = hits["fixed_joint"] & hits["adaptive"]
        y = data["y"].numpy()
        fixed = int(hits["pgd"].sum())
        attacks = int(hits["adaptive"].sum())
        print(name,len(ids),{k:int(v.sum()) for k,v in hits.items()},info["seconds"])
        summary.append(dict(method=name,n=len(y),**{k:int(v.sum()) for k,v in hits.items()},
                            pgd_to_adaptive_pp=round((attacks-fixed)*100/len(y),4),
                            grad_min=float(info["grad"].min()),grad_max=float(info["grad"].max()),
                            linf_max=float(info["linf"].max()),seconds=info["seconds"],peak_MiB=info["peak"]))
        for k,cls in enumerate(spec["classifier"]["classes"]):
            m = y==k
            by_class.append(dict(method=name,subset=cls,n=int(m.sum()),**{r:int(v[m].sum()) for r,v in hits.items()}))
        for i,s in enumerate(ids):
            observations.append(dict(method=name,sample=s,label=int(y[i]),grad=float(info["grad"][i]),
                                     linf=float(info["linf"][i]),**{k:int(v[i]) for k,v in pred.items()}))
    if not args.check_only:
        dest = DOC/root.name
        dest.mkdir(exist_ok=True,parents=True)
        atomic_json(dest/"protocol.json",dict(config=cfg,hashes=hashes))
        for filename,rows in (("summary",summary),("pred",observations),("by_class",by_class),
                              ("paired",compare(groups))):
            if rows:
                write_rows(dest/(filename+".csv"),rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int,default=20)
    p.add_argument("--count",type=int,choices=range(10,101,10),default=100)
    p.add_argument("--loss",default="ce",choices=("ce","margin"))
    p.add_argument("--eot",type=int,default=2,choices=(2,4,8))
    p.add_argument("--methods",nargs="+",default=adaptive.PRIMARY)
    p.add_argument("--check-only",action="store_true")
    run(p.parse_args())
