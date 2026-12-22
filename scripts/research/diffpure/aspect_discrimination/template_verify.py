"""Independently verify clean template predictions and exact 8/255 box witnesses."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, file_hash, init, json_hash, read, source
from data import load, save, since, valid, write_rows
from fixed import scenarios
from report import csv_rows, contrast
from template_bank import SIZE, ROOT, configs, protocol
from template_scores import partitions
from advpur.research.diffpure.aspect_discrimination import templates as t,box_verify as box

RADIUS = 8
GUARD_INT = math.ceil(t.GUARD*255*t.SCALE)
SAVE = OUT/"verified"


def rows_for(stage):
    records = {}
    for r in csv_rows(DOC/"template_margins.csv"):
        if r["stage"]==stage:
            records.setdefault(r["bank"],[]).append(r)
    return records


def verify(chips,y,ids,w,ref,stage,bank):
    start = time.monotonic()
    scores,dist = box.integer_scores(chips,w)
    if [r["sample"] for r in ref]!=ids or [int(r["label"]) for r in ref]!=y.tolist():
        raise ValueError("Independent sample order mismatch")
    if not np.array_equal(scores.argmax(1)//w.shape[1],[int(r["raw_clean"]) for r in ref]):
        raise ValueError("Integer clean scores disagree")
    checked = [None]*len(y)
    witness_ids,examples = [],[]
    for label in sorted(set(y)):
        index = np.flatnonzero(y==label)
        lower,rivals = box.pair_rows(scores[index],dist,int(label),w.shape[1],RADIUS)
        if not np.array_equal(lower.min(1),[int(ref[i]["margin8"]) for i in index]):
            raise ValueError("Independent integer pass disagrees")
        for local,i in enumerate(index):
            if lower[local].min()>GUARD_INT:
                status,count,iters,rival,point = "robust",0,0,-1,None
            else:
                status,count,iters,rival,point = box.verify_one(chips[i],w,label,rivals,lower[local],
                                                               RADIUS,GUARD_INT)
            digest = ""
            if status=="error":
                witness_ids.append(int(i))
                examples.append(point.astype(np.int32))
                digest = hashlib.sha256(examples[-1].astype("<i4").tobytes()).hexdigest()
            checked[i] = dict(stage=stage,bank=bank,sample=ids[i],label=int(label),status=status,
                              challenged=count,iterations=iters,rival=rival,sha256=digest)
    indices = torch.tensor(witness_ids,dtype=torch.long)
    points = torch.from_numpy(np.stack(examples)) if examples else torch.empty((0,SIZE*SIZE),dtype=torch.int32)
    print(stage,bank,dict(Counter(r["status"] for r in checked)),since(start),flush=True)
    return dict(rows=checked,indices=indices,points=points)


def check_data(record,clean,y,weights):
    idx,points = record["indices"],record["points"]
    rows = record["rows"]
    if (len(rows)!=len(y) or sorted(idx.tolist())!=[i for i,r in enumerate(rows) if r["status"]=="error"]
            or len(idx)!=len(points)):
        raise ValueError("Witness count mismatch")
    if not len(idx):
        return
    net = t.TemplateClassifier(weights)
    x = clean[idx].clone()
    corner = (128-SIZE)//2
    x[:,:,corner:corner+SIZE,corner:corner+SIZE] = points.view(-1,1,SIZE,SIZE).float()/(255*box.MIX)
    if x.min()<0 or x.max()>1 or (x-clean[idx]).abs().max()>RADIUS/255+2e-6:
        raise ValueError("Constructed witness outside box")
    if (net(x).argmax(1)==y[idx]).any():
        raise ValueError("Reconstructed float32 chip failed to reproduce an error")


def run(args):
    init("cpu",.1)
    spec = source()
    key = json_hash(protocol(spec))
    cfg = dict(protocol=key,source=json_hash(spec),mix=box.MIX,radius=RADIUS,guard=GUARD_INT,
               code={p.name:file_hash(p) for p in (Path(__file__),Path(box.__file__))})
    start = time.monotonic()
    rows,stats,deltas = [],[],[]
    for stage in args.stages:
        data = scenarios(spec,stage)
        gt = data["y"]
        ids = data["ids"]
        groups = partitions(stage,ids,gt,spec)
        crop = (128-SIZE)//2
        center = data["raw"][:,0,crop:crop+SIZE,crop:crop+SIZE].numpy().reshape(len(gt),-1)
        chips = np.rint(center.astype(np.float64)*255).astype(np.int64)
        if not np.array_equal(chips.astype(np.float32)/255,center):
            raise ValueError("Non-8-bit center")
        refs = rows_for(stage)
        results = {}
        for bank in args.banks:
            weights = load(ROOT/(bank+".pt"),[key,bank])["weights"]
            t.check_precision(weights)
            path = SAVE/stage/(bank+".pt")
            identity = [json_hash(cfg),stage,bank,file_hash(ROOT/(bank+".pt")),json_hash(ids)]
            if not valid(path,identity):
                r = verify(chips,gt.numpy(),ids,weights.numpy().astype(np.int64),refs[bank],stage,bank)
                check_data(r,data["raw"],gt,weights)
                save(path,r,identity)
            r = load(path,identity)
            check_data(r,data["raw"],gt,weights)
            rows.extend(r["rows"])
            status = np.array([v["status"] for v in r["rows"]])
            results[bank] = status=="robust"
            for sub,m in groups:
                nums = Counter(status[m].tolist())
                n = int(m.sum())
                stats.append(dict(stage=stage,bank=bank,subset=sub,n=n,robust=nums["robust"],
                                  clean_error=nums["clean_error"],witness=nums["error"],unresolved=nums["open"],
                                  lower=round(100*nums["robust"]/n,4),
                                  upper=round(100*(nums["robust"]+nums["open"])/n,4)))
        if len(results)==len(configs()):
            for mode in ("mean","unshrunk","cluster","shuffle"):
                ref = np.stack([h for k,h in results.items() if k.split("_")[0]==mode])
                for subset,m in groups:
                    deltas.append(dict(stage=stage,method="angle",ref=mode,subset=subset,
                                       **contrast(results["angle"][m],ref[:,m])))
    if not args.check_only:
        if set(args.banks)!=set(configs()) or set(args.stages)!={"test","vv"}:
            raise ValueError("Partial audit must use --check-only")
        write_rows(DOC/"box_verify.csv",stats)
        write_rows(DOC/"box_paired.csv",deltas)
        write_rows(DOC/"box_images.csv",rows)
        atomic_json(DOC/"box_protocol.json",cfg)
    print("verified",len(rows),since(start),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banks",nargs="+",choices=list(configs()),default=list(configs()))
    p.add_argument("--stages",nargs="+",choices=("test","vv"),default=["test","vv"])
    p.add_argument("--check-only",action="store_true")
    run(p.parse_args())
