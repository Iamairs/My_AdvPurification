"""Confirm large effects on the next 10 images per class in the original random order."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import BASE,DOC,OUT,classifier,file_hash,init,json_hash,purifier,read,source,split,write_once,atomic_json
from data import evaluation,gpu_memory,load,save,since,valid
import adaptive
import summarize_adaptive as report
from systems import chain_for
from advpur.common.attacks import pgd

ROOT = OUT/"confirm_margin_eot4_n100_b20"
DEFAULT = ("ddim","fusion_angle","post_angle")


def draw(candidates,previous,excluded,seed):
    if len(candidates)!=10 or len(previous)!=100 or len(set(previous))!=100:
        raise ValueError("First sample must be stratified")
    rng = np.random.default_rng(seed)
    chosen = [rng.permutation([x for x in group if x not in excluded]) for group in candidates]
    if min(map(len,chosen))<20:
        raise ValueError("Insufficient images")
    ids = [str(g[k]) for k in range(20) for g in chosen]
    if ids[:100]!=previous or len(set(ids))!=200 or excluded.intersection(ids):
        raise ValueError("Cannot reproduce the registered sample")
    return ids[100:]


def prepare(args):
    spec = source()
    ds = split(spec,"test")
    catalog = read(OUT/"catalog.json")
    exclude = set(spec["ids"]["test"][:200]) | set(read(BASE/"transfer/protocol.json")["ids"])
    if len(exclude)!=400 or catalog["source"]!=json_hash(spec) or catalog["seed"]!=122307:
        raise ValueError("Unexpected cohort source")
    by_class = [[r["output"] for r in ds.records if r["class"]==cls] for cls in ds.classes]
    ids = draw(by_class,catalog["held"],exclude,catalog["seed"])
    d = evaluation(spec)
    lookup = {k:i for i,k in enumerate(d["ids"])}
    index = torch.tensor([lookup[k] for k in ids])
    data = {k:d[k][index] for k in ("raw","raw_pgd","raw_aa","y")}
    if data["y"].tolist()!=list(range(10))*10:
        raise ValueError("Non-stratified second cohort")
    meta = adaptive.protocol(spec,args,ids)
    meta.update(check=388002,search=391050,decision=401061,
                previous=json_hash(catalog["held"]),excluded=sorted(exclude),seed=catalog["seed"])
    meta["code"][Path(__file__).name] = file_hash(Path(__file__))
    report.check_cohort(spec,meta,data,ids)
    write_once(ROOT/"protocol.json",meta)
    write_once(DOC/"confirm_ids.json",dict(ids=ids,seed=meta["seed"],previous=meta["previous"],
                                          exclusion_count=len(exclude),source=meta["source"]))
    return spec,data,ids,meta,ROOT


def run(args):
    if not args.device and not (args.prepare or args.report):
        raise ValueError("Specify a device for evaluation")
    init(args.device or "cpu",.45)
    if args.report:
        return report.run(args,prepare)
    spec,data,ids,cfg,root = prepare(args)
    if args.prepare:
        print("Verified 100 previously selected and 100 additional IDs",json_hash(ids))
        return
    base,pur = classifier(spec,args.device),purifier(spec,args.device)
    for name in args.methods:
        net,digest = chain_for(name,spec,pur,base,args.device)
        folder = root/name
        key = [json_hash(cfg),name,digest]
        counts = dict(clean=0,pgd=0,aa=0,adaptive=0)
        elapsed = 0
        for j in range(0,len(ids),cfg["batch"]):
            sl = slice(j,j+cfg["batch"])
            tag,path = [*key,j],folder/f"{j:03d}.pt"
            if not valid(path,tag):
                clock = time.monotonic()
                x,y = data["raw"][sl].to(args.device),data["y"][sl].to(args.device)
                grad = adaptive.check(net,x,y,cfg["check"]+j)
                torch.manual_seed(cfg["search"]+j)
                adv = pgd.pgd_eot(net,x,y,cfg["config"])
                inputs = dict(clean=x,pgd=data["raw_pgd"][sl].to(args.device),
                              aa=data["raw_aa"][sl].to(args.device),adaptive=adv)
                pred = adaptive.score(net,inputs,y,cfg["decision"]+j,cfg["repeats"])
                result = dict(ids=ids[sl],y=y.cpu(),grad=grad,adv=adv.cpu(),pred=pred,seconds=since(clock),
                              linf=(adv-x).abs().flatten(1).amax(1).cpu(),peak=gpu_memory(args.device))
                save(path,result,tag)
            r = load(path,tag)
            report.verify_batch(r,data["raw"][sl],data["y"][sl],ids[sl],cfg["config"]["epsilon"])
            for k,v in r["pred"].items():
                counts[k] += int((v==r["y"]).sum())
            elapsed += r["seconds"]
            print(name,j+len(r["ids"]),counts,r["seconds"],flush=True)
        atomic_json(folder/"complete.json",dict(key=key,counts=counts,seconds=elapsed))
        del net


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods",nargs="+",default=DEFAULT)
    parser.add_argument("--device")
    ctl = parser.add_mutually_exclusive_group()
    ctl.add_argument("--prepare",action="store_true")
    ctl.add_argument("--report",action="store_true")
    parser.set_defaults(batch=20,eot=4,count=100,loss="margin",check_only=False)
    run(parser.parse_args())
