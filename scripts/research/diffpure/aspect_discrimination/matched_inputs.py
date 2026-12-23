"""Cross fixed and direct inputs with five frozen readouts, keeping the DDIM path paired."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,classifier,file_hash,init,json_hash,purifier,source
from data import load,save,since,valid,write_rows
from systems import chain_for
from replay_candidates import CORE,fingerprint
from paired_whitebox import DIRECT
from verify_archive import json_data
import second_cohort
import summarize_adaptive as report
from advpur.research.diffpure.aspect_discrimination import matched_readouts as readers

NEAR,SAME = CORE[1:3]
COHORTS = ("primary","confirm")
INPUTS = ("clean","pgd","aa",*CORE)
ROOT = OUT/"matched_inputs"
EXAMPLES = ROOT/"examples.pt"


def prepare(i,spec,base):
    args = argparse.Namespace(count=100,batch=20,loss="margin",eot=4)
    protocol = json_data(DIRECT[i]+"/protocol")
    _,d,ids,cfg,root = (second_cohort.prepare if i else report.setup)(args)
    if cfg!=protocol["config"] or cfg["repeats"]!=5 or cfg["batch"]!=20 or len(ids)!=100:
        raise ValueError("Unexpected decision protocol")
    pool = dict(clean=d["raw"],pgd=d["raw_pgd"],aa=d["raw_aa"])
    expected,hashes = {},{}
    for name in CORE:
        digest = chain_for(name,spec,None,base,"cpu")[1]
        if digest!=protocol["hashes"][name]:
            raise ValueError("Model source differs from the original run")
        pred,_,record = report.gather(root,name,digest,cfg,d,ids)
        pool[name] = record["adv"]
        expected[name] = pred
        hashes[name] = digest
    meta = dict(cohort=COHORTS[i],protocol=json_hash(protocol),source=cfg["source"],batch=20,repeats=5,
                ids=ids,decision=cfg["decision"],models=hashes,inputs={k:fingerprint(x) for k,x in pool.items()},
                forward=file_hash(Path(readers.__file__)))
    return ids,d["y"],pool,expected,meta


def verify(rep,ids,key,expected,sl):
    if rep["ids"]!=ids or set(rep["pred"])!=set(CORE) or set(rep["gap"])!=set(CORE) or set(rep["rms"])!={NEAR,SAME}:
        raise ValueError("Unexpected result keys")
    checked = 0
    for name in CORE:
        v,gap = rep["pred"][name],rep["gap"][name]
        if (v.shape!=(len(ids),) or gap.shape!=v.shape or v.min()<0 or v.max()>=10
                or not torch.isfinite(gap).all()):
            raise ValueError("Invalid prediction")
        if key in ("clean","pgd","aa") or key==name:
            ref = expected[name]["adaptive" if key==name else key][sl]
            if not torch.equal(v,ref):
                raise ValueError(f"Direct prediction mismatch {key} {name} {ids}")
            checked += len(v)
    for v in rep["rms"].values():
        if v.shape!=(len(ids),) or not torch.isfinite(v).all() or v.min()<0 or v.max()>8.0001:
            raise ValueError("Invalid edit magnitude")
    return checked


def summarize(rows):
    summary = []
    for cohort in (*COHORTS,"pooled"):
        for key in INPUTS:
            subset = [r for r in rows if r["input"]==key and (cohort=="pooled" or r["cohort"]==cohort)]
            n = len(subset)
            if n!=(200 if cohort=="pooled" else 100) or len({r["sample"] for r in subset})!=n:
                raise ValueError("Unmatched inputs")
            ref = np.array([r["ddim"]==r["label"] for r in subset])
            gap = np.array([r["ddim_gap"] for r in subset])
            for name in CORE:
                hit = np.array([r[name]==r["label"] for r in subset])
                new = np.array([r[name+"_gap"] for r in subset])
                diff = new-gap
                rescued = int((~ref & hit).sum())
                if (hit & (new<0)).any() or (~hit & (new>0)).any():
                    raise ValueError("True-class margin disagrees with prediction")
                stats = dict(cohort=cohort,input=key,method=name,correct=int(hit.sum()),ddim=int(ref.sum()),
                             wrong_before=int((~ref).sum()),gap_improved_on_wrong=int((~ref & (diff>0)).sum()),
                             mean_before_on_wrong=float(gap[~ref].mean()) if not ref.all() else "",
                             mean_gain_on_wrong=float(diff[~ref].mean()) if not ref.all() else "",
                             mean_gap=float(new.mean()),median_gap=float(np.median(new)),
                             edit_rms=float(np.mean([r[name+"_rms"] for r in subset])) if name in (NEAR,SAME) else "",
                             **report.matched(hit,ref))
                if stats["saved"]!=rescued:
                    raise ValueError("Incorrect correction count")
                summary.append(stats)
    return summary


def run(device):
    init(device or "cpu",.35)
    spec = source()
    base = classifier(spec,"cpu")
    if device:
        netbase,pur = classifier(spec,device),purifier(spec,device)
        systems = {k:chain_for(k,spec,pur,netbase,device) for k in CORE}
        models = {k:net for k,(net,_) in systems.items()}
    total = checked = 0
    rows,examples = [],{}
    config = dict(code=file_hash(Path(__file__)),runs=[])
    for i,cohort in enumerate(COHORTS):
        ids,y,pool,expected,meta = prepare(i,spec,base)
        if device and any(digest!=meta["models"][k] for k,(_,digest) in systems.items()):
            raise ValueError("GPU reader source differs")
        config["runs"].append(meta)
        digest = json_hash(meta)
        for key in INPUTS:
            count = 0
            for j in range(0,len(ids),20):
                sl = slice(j,j+20)
                path = ROOT/cohort/key/f"{j:03d}.pt"
                tag = [digest,key,j]
                if not valid(path,tag):
                    if not device:
                        raise ValueError(f"Missing matched forward pass {path}")
                    start = time.monotonic()
                    result = readers.measure(models,pool[key][sl].to(device),y[sl].to(device),meta["decision"]+j,
                                             example=NEAR if key in ("pgd",NEAR) else None)
                    result.update(ids=ids[sl],seconds=since(start))
                    verify(result,ids[sl],key,expected,sl)
                    save(path,result,tag)
                part = load(path,tag)
                checked += verify(part,ids[sl],key,expected,sl)
                total += part["seconds"]
                for k,s in enumerate(ids[sl]):
                    r = dict(cohort=cohort,input=key,sample=s,label=int(y[j+k]))
                    for group,suffix,convert in (("pred","",int),("gap","_gap",float),("rms","_rms",float)):
                        r.update({m+suffix:convert(v[k]) for m,v in part[group].items()})
                    rows.append(r)
                    count += r[NEAR]==r["label"]
                    if key in ("pgd",NEAR):
                        tab = examples.setdefault(s,dict(clean=pool["clean"][j+k].clone()))
                        tab[key] = dict(x=pool[key][j+k].clone(),**{m:v[k].clone() for m,v in part["preview"].items()})
            print(cohort,key,"near",count,"total seconds",round(total,2),flush=True)
    if checked!=4000 or len(examples)!=200:
        raise ValueError("Not all fixed or original direct predictions were reproduced")
    summary = summarize(rows)
    config.update(seconds=round(total,2),reproduced=checked,classes=spec["classifier"]["classes"])
    write_rows(DOC/"matched_inputs_images.csv",rows)
    write_rows(DOC/"matched_inputs.csv",summary)
    save(EXAMPLES,examples,[json_hash(config)])
    atomic_json(DOC/"matched_inputs_protocol.json",config)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",help="Without this option, only re-read and validate the local scores")
    run(p.parse_args().device)
