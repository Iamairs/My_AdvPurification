"""Paired fixed-input comparisons for frozen prototype readouts and their controls."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, OUT, classifier, file_hash, init, json_hash, read, source, atomic_json
from data import gpu_memory, load, since, write_rows
from fixed import scenarios
from report import contrast, csv_rows, fixed_scores, main_routes
from prototype_bank import ROOT, LAYERS, SEEDS, TEMP, protocol, recipes, restore
from advpur.research.diffpure.aspect_discrimination import prototypes as proto

STAGES = ("val","test","repeat","vv","transfer")


def load_banks(spec,device):
    cfg = protocol(spec)
    key = json_hash(cfg)
    recorded = read(DOC/"prototype_protocol.json")
    if read(ROOT/"complete.json")["protocol"]!=key or recorded["config"]!=cfg:
        raise ValueError("Incorrect bank settings")
    banks = defaultdict(dict)
    for name,r in recipes().items():
        path = ROOT/(name+".pt")
        if file_hash(path)!=recorded["hashes"][name]:
            raise ValueError("Bank hash mismatch")
        data = load(path,[key,name])
        banks[r["layer"]][name] = (data["centers"].to(device),data["counts"].to(device))
    return banks


def key(name):
    if any(name.endswith("_"+str(s)) for s in SEEDS):
        return name.rsplit("_",1)[0]
    return name


@torch.no_grad()
def predict(base,banks,images,device,check=None):
    output = {}
    for layer in LAYERS:
        vectors = torch.cat([proto.representation(base,x.to(device),layer) for x in images.split(64)])
        for name,(centers,counts) in banks[layer].items():
            for pooling in ("soft","max"):
                scores = proto.logits(vectors,centers,counts,TEMP,pooling)
                if not torch.isfinite(scores).all():
                    raise ValueError("Invalid prototype logits")
                method = "proto_"+pooling+"_"+name
                if check is not None and layer=="l3s" and pooling=="soft":
                    net = restore(method,check,base,device)[0]
                    actual = net(images[:64].to(device))
                    torch.testing.assert_close(actual,scores[:64],atol=2e-4,rtol=2e-5)
                output[method] = scores.argmax(1).cpu().numpy()
    return output


def subsets(stage,y,ids):
    groups = [("all",np.ones(len(ids),bool))]
    if stage in ("test","vv"):
        groups += [("BMP2",y==1),("T72",y==7)]
    if stage=="vv":
        meta = {r["sample"]:r for r in csv_rows(DOC/"vv_angles.csv")}
        serials = np.array([meta[k]["serial"] for k in ids])
        groups.extend(("serial_"+s,serials==s) for s in sorted(set(serials)))
    return groups


def targets():
    for layer in LAYERS:
        for bins in ((24,12) if layer=="l3s" else (24,)):
            for pooling in ("soft","max"):
                anchor = f"proto_{pooling}_{layer}_"
                for ref in ("mean","gallery","shuffle"+str(bins),"cluster"+str(bins)):
                    yield anchor+"angle"+str(bins),anchor+ref
    for kind in ("angle24","gallery","mean"):
        for layer in ("l3","l4"):
            yield "proto_soft_l3s_"+kind,"proto_soft_"+layer+"_"+kind


def stats(stage,route,hits,groups,results,differences):
    grouped = defaultdict(list)
    for name,h in hits.items():
        grouped[key(name)].append(h)
    arrays = {k:np.stack(v) for k,v in grouped.items()}
    for subset,mask in groups:
        summary = dict(stage=stage,route=route,subset=subset)
        base = arrays["ddim"][:,mask]
        for name,v in arrays.items():
            if subset.startswith("serial_") and not name.startswith("proto_soft_l3s_"):
                continue
            acc = v[:,mask].mean(1)*100
            results.append(dict(**summary,method=name,runs=len(v),accuracy=round(float(acc.mean()),4),
                                sd=round(float(acc.std(ddof=1)),4) if len(v)>1 else "",
                                **contrast(v[:,mask],base)))
        for a,b in targets():
            if subset.startswith("serial_") and not a.startswith("proto_soft_l3s_"):
                continue
            differences.append(dict(**summary,method=a,ref=b,**contrast(arrays[a][:,mask],arrays[b][:,mask])))


def run(device):
    init(device,.14)
    start = time.monotonic()
    spec = source()
    base = classifier(spec,device)
    banks = load_banks(spec,device)
    rows,paired,individual,preds = [],[],[],[]
    timings = {}
    for stage in STAGES:
        data = scenarios(spec,stage)
        ids,y,fixed = fixed_scores(spec,stage,["ddim"])
        if ids!=data["ids"] or not np.array_equal(y,data["y"].numpy()):
            raise ValueError("Data source or labels changed")
        if set(ids).intersection(read(OUT/"cache/train/protocol.json")["ids"]):
            raise ValueError("Evaluation and bank overlap")
        groups = subsets(stage,y,ids)
        routes = main_routes(stage)
        joint = {}
        for route in (["raw"] if "raw" in data else [])+routes:
            values = predict(base,banks,data[route],device,spec if stage=="val" and route=="clean" else None)
            values["ddim"] = fixed["ddim"][route]["pred"]
            hits = {n:v==y for n,v in values.items()}
            if route in routes:
                joint = {n:joint.get(n,True)&h for n,h in hits.items()}
            if stage=="test":
                # Max pooling over all training chips must match the independent nearest-chip audit.
                for layer,ref in (("l3s","L3spatial"),("l4","L4")):
                    record, = [r for r in csv_rows(DOC/"teacher_retrieval.csv")
                               if r["layer"]==ref and r["route"]==route and r["subset"]=="all"]
                    if int(hits["proto_max_"+layer+"_gallery"].sum())!=round(float(record["nearest_class_acc"])*len(y)):
                        raise ValueError("Nearest-neighbor audit did not reproduce")
            stats(stage,route,hits,groups,rows,paired)
            for method,v in hits.items():
                individual.append(dict(stage=stage,route=route,method=method,n=len(y),correct=int(v.sum())))
            if stage in ("test","repeat","vv"):
                keep = {n:v for n,v in values.items() if n.startswith("proto_soft_l3s_") or n=="ddim"}
                for i,sid in enumerate(ids):
                    preds.append(dict(stage=stage,route=route,sample=sid,label=int(y[i]),**{n:int(v[i]) for n,v in keep.items()}))
            print(stage,route,[(n,round(float(v.mean()*100),2)) for n,v in hits.items()
                  if n.startswith("proto_soft_l3s_") and ("24" in n or "gallery" in n or "mean" in n)
                  and (not n[-4:].isdigit() or n.endswith("_2901"))],since(start),flush=True)
        if stage!="transfer":
            stats(stage,"joint",joint,groups,rows,paired)
        timings[stage] = since(start)
        del data
    for suffix,items in (("fixed",rows),("paired",paired),("individual",individual),("pred",preds)):
        write_rows(DOC/f"prototype_{suffix}.csv",items)
    atomic_json(DOC/"prototype_run.json",dict(seconds=timings,peak_MiB=gpu_memory(device),
                settings=json_hash(protocol(spec)),code=file_hash(Path(__file__))))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
