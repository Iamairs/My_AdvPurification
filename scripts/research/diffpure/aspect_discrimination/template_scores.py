"""Evaluate direct, post-DDIM and bounded fusion readouts; audit exact integer lower bounds."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, classifier, file_hash, init, json_hash, read, source
from data import gpu_memory, load, since, write_rows
from fixed import scenarios
from report import contrast, csv_rows, fixed_scores
from template_bank import AMPLITUDE, ROOT, SIZE, configs, protocol
from advpur.research.diffpure.aspect_discrimination import templates as t

RADII = (4,8,12)


def partitions(stage,ids,labels,spec):
    groups = [("all",np.ones(len(ids),bool))]
    meta = csv_rows(DOC/("vv_angles.csv" if stage=="vv" else "soc_angles.csv"))
    lookup = {r["sample"]:r for r in meta}
    if (len(set(ids))!=len(ids) or any(lookup[k]["split"]!=stage or int(lookup[k]["label"])!=y
                                     for k,y in zip(ids,labels.tolist()))):
        raise ValueError("Unexpected split")
    if stage=="test" and ids!=spec["ids"]["test"]:
        raise ValueError("Unexpected SOC order")
    if stage=="test":
        groups.append(("held",np.isin(ids,read(OUT/"catalog.json")["held"])))
    for i,cls in enumerate(spec["classifier"]["classes"]):
        if (labels==i).any():
            groups.append((cls,(labels==i).numpy()))
    if stage=="vv":
        serials = np.array([lookup[s]["serial"] for s in ids])
        groups.extend(("serial_"+q,serials==q) for q in sorted(set(serials)))
    return groups


def aggregate(stage,all_hits,groups,metrics,paired):
    merged = defaultdict(list)
    for name,record in all_hits.items():
        group = name.split("_")[0]
        merged[group].append(record)
    for metric in all_hits["angle"]:
        values = {k:np.stack([x[metric] for x in records]) for k,records in merged.items()}
        for subset,m in groups:
            for k,v in values.items():
                acc = v[:,m].mean(1)*100
                metrics.append(dict(stage=stage,method=k,metric=metric,subset=subset,n=int(m.sum()),
                                    seeds=len(acc),correct=round(float(v[:,m].sum(1).mean()),4),
                                    accuracy=round(float(acc.mean()),4),
                                    sd=round(float(acc.std(ddof=1)),4) if len(acc)>1 else ""))
                if k!="angle" and subset in ("all","held","BMP2","T72"):
                    paired.append(dict(stage=stage,method="angle",ref=k,metric=metric,subset=subset,
                                       **contrast(values["angle"][:,m],v[:,m])))


@torch.no_grad()
def evaluate(net,raw,z,aux,route):
    raw_score = net(raw)
    post = net(z)
    joint = raw_score+AMPLITUDE*aux
    if not all(torch.isfinite(v).all() for v in (raw_score,post,joint)):
        raise ValueError("Invalid template output")
    return {k+"_"+route:v.argmax(1) for k,v in (("raw",raw_score),("post",post),("fusion",joint))}


def run(device):
    init(device,.1)
    start = time.monotonic()
    spec = source()
    model = classifier(spec,device)
    cfg = protocol(spec)
    key = json_hash(cfg)
    recorded = read(DOC/"template_protocol.json")
    if recorded["config"]!=cfg or read(ROOT/"complete.json")["protocol"]!=key:
        raise ValueError("Incorrect template settings")
    rows,paired,individual,margins = [],[],[],[]
    for stage in ("val","test","vv"):
        data = scenarios(spec,stage)
        ids,y = data["ids"],data["y"]
        groups = partitions(stage,ids,y,spec)
        raw = t.to_pixels(data["raw"],SIZE)
        check_id,labels,previous = fixed_scores(spec,stage,["ddim"])
        if ids!=check_id or not np.array_equal(labels,y.numpy()):
            raise ValueError("Labels changed")
        routes = {"clean":"raw","pgd":"raw_pgd","aa":"raw_aa"}
        if stage=="vv":
            routes.pop("aa")
        if stage=="val":
            routes = {"clean":"raw","current":"raw_current","old":"raw_old"}
        aux = {}
        with torch.no_grad():
            for r in routes:
                out = torch.cat([model(z.to(device)).cpu() for z in data[r].split(64)])
                if not np.array_equal(out.argmax(1).numpy(),previous["ddim"][r]["pred"]):
                    raise ValueError("Fixed predictions not reproduced")
                aux[r] = out.double().softmax(1)
        accum = {}
        for name in configs():
            path = ROOT/(name+".pt")
            if file_hash(path)!=recorded["hashes"][name]:
                raise ValueError("Weights changed")
            weights = load(path,[key,name])["weights"]
            net = t.TemplateClassifier(weights)
            scores,bounds,single = t.integer_margins(raw,y,weights,RADII)
            exact = scores.double()/(t.SCALE*255)
            if (exact-net(data["raw"])).abs().max()>=t.GUARD/2:
                raise ValueError("Inconsistent integer guard")
            pred = {}
            for r,k in routes.items():
                if (data[k]-data["raw"]).abs().max()>8/255+2e-6:
                    raise ValueError("Fixed cache budget mismatch")
                pred.update(evaluate(net,data[k],data[r],aux[r],r))
            hits = {k:v==y for k,v in pred.items()}
            for radius in RADII:
                for mode,score in (("raw",t.certified(bounds[radius])),
                                   ("single",t.certified(single[radius])),
                                   ("fusion",t.certified(bounds[radius],AMPLITUDE))):
                    hits[f"cert_{mode}_{radius}"] = score
            for mode in ("raw","post","fusion"):
                hits[mode+"_joint"] = torch.stack([hits[mode+"_"+r] for r in routes]).all(0)
                if mode!="post" and (hits["cert_"+mode+"_8"] & ~hits[mode+"_joint"]).any():
                    raise ValueError("Certified chip misclassified within budget")
            accum[name] = {k:v.numpy() for k,v in hits.items()}
            individual.extend(dict(stage=stage,bank=name,metric=metric,n=len(y),correct=int(v.sum()))
                              for metric,v in hits.items())
            for i,sid in enumerate(ids):
                margins.append(dict(stage=stage,bank=name,sample=sid,label=int(y[i]),
                    **{f"margin{r}":int(bounds[r][i]) for r in RADII},single8=int(single[8][i]),
                    **{mode+"_"+r:int(pred[mode+"_"+r][i]) if mode+"_"+r in pred else ""
                       for mode in ("raw","post","fusion") for r in ("clean","pgd","aa","current","old")}))
            print(stage,name,len(y),*(int(hits[k].sum()) for k in
                  ("raw_clean","cert_raw_8","cert_fusion_8","post_clean","fusion_clean")),since(start),flush=True)
        aggregate(stage,accum,groups,rows,paired)
        del data
    for suffix,items in (("fixed",rows),("paired",paired),("individual",individual),("margins",margins)):
        write_rows(DOC/f"template_{suffix}.csv",items)
    atomic_json(DOC/"template_run.json",dict(code=file_hash(Path(__file__)),config=key,seconds=since(start),
                radii=list(RADII),units="1/(255*32768)",peak_MiB=gpu_memory(device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
