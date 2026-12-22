"""Measure what a change of classifier alone does on the original [0,1] inputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, classifier, file_hash, init, json_hash, read, source
from data import gpu_memory, since, write_rows
from fixed import scenarios
from report import contrast, csv_rows, fixed_scores
from systems import resolve_system
from advpur.common.attacks import pgd

METHODS = ("ddim","proto_soft_l3s_angle24","proto_soft_l3s_cluster24_2901",
           "proto_soft_l3s_gallery","proto_soft_l3s_shuffle24_2901","proto_soft_l3s_mean",
           "clf_ce_8101","clf_near_8101","clf_same_8101")
BATCH = 20


def refs(spec,stage,ids,y):
    rows = [r for r in csv_rows(DOC/"prototype_pred.csv") if r["stage"]==stage]
    result = {}
    for route in (("clean","pgd","aa") if stage=="test" else ("clean","pgd")):
        group = [r for r in rows if r["route"]==route]
        if [r["sample"] for r in group]!=ids or [int(r["label"]) for r in group]!=y.tolist():
            raise ValueError("Prototype IDs mismatch")
        for method in METHODS:
            if method in group[0]:
                result[method,route] = np.array([int(r[method]) for r in group])
    keys,labels,heads = fixed_scores(spec,stage,[n for n in METHODS if not n.startswith("proto_")])
    if ids!=keys or not np.array_equal(labels,y.numpy()):
        raise ValueError("Original head order mismatch")
    for m,d in heads.items():
        for k,v in d.items():
            result[m,k] = v["pred"]
    return result


@torch.no_grad()
def score(net,x,device):
    out = torch.cat([net(z.to(device)).cpu() for z in x.split(64)])
    if not torch.isfinite(out).all():
        raise ValueError("Invalid deterministic score")
    return out.argmax(1).numpy()


def direct(net,x,y,cfg,device):
    preds,linf = [],[]
    for j in range(0,len(y),BATCH):
        v,labels = x[j:j+BATCH].to(device),y[j:j+BATCH].to(device)
        torch.manual_seed(191050+j)
        attacked = pgd.pgd_eot(net,v,labels,cfg)
        if attacked.min()<0 or attacked.max()>1:
            raise ValueError("Invalid PGD range")
        preds.extend(score(net,attacked,device).tolist())
        linf.extend((attacked-v).abs().flatten(1).amax(1).cpu().tolist())
    if max(linf)>cfg["epsilon"]+2e-6:
        raise ValueError("PGD budget")
    return np.asarray(preds),linf


def run(device):
    init(device,.1)
    start = time.monotonic()
    spec = source()
    base = classifier(spec,device)
    ids = read(OUT/"catalog.json")["held"]
    cfg = dict(norm="linf",epsilon=8/255,step_size=2/255,steps=20,restarts=1,
               eot=1,random_start=True,loss="ce")
    hashes,rows,preds,verification,details = {},[],[],[],[]
    for stage in ("test","vv"):
        data = scenarios(spec,stage)
        y = data["y"]
        after = refs(spec,stage,data["ids"],y)
        routes = [("clean","raw"),("pgd","raw_pgd")]
        if stage=="test":
            routes.append(("aa","raw_aa"))
        keys = {k:i for i,k in enumerate(data["ids"])}
        if len(keys)!=len(y):
            raise ValueError("Repeated chip")
        subsets = [("all",np.ones(len(y),bool)),("BMP2",y.numpy()==1),("T72",y.numpy()==7)]
        if stage=="test":
            ix = torch.tensor([keys[k] for k in ids])
            subsets.append(("held",np.isin(np.arange(len(y)),ix.numpy())))
        predicted = {}
        for method in METHODS:
            net,adapter,digest = resolve_system(method,spec,base,device)
            if adapter is not None:
                raise ValueError("Net-only ablation required")
            hashes[method] = digest
            for route,k in routes:
                raw = score(net,data[k],device)
                if (method,k) in after and not np.array_equal(raw,after[method,k]):
                    raise ValueError(f"Raw prediction mismatch for {method}, {route}")
                predicted[method,route] = raw
                before = raw==y.numpy()
                purified = after[method,route]==y.numpy()
                for subset,m in subsets:
                    rows.append(dict(stage=stage,route=route,method=method,subset=subset,
                                     without=round(100*float(before[m].mean()),4),
                                     with_ddim=round(100*float(purified[m].mean()),4),
                                     **contrast(purified[m],before[m])))
            if stage=="test":
                attacked,norms = direct(net,data["raw"][ix],y[ix],cfg,device)
                gt = y[ix].numpy()
                values = {r:int((predicted[method,r][ix.numpy()]==gt).sum()) for r,_ in routes}
                verification.append(dict(method=method,n=len(ids),**values,own_pgd=int((attacked==gt).sum()),
                                         linf=max(norms)))
                for j,sid in enumerate(ids):
                    details.append(dict(sample=sid,method=method,label=int(gt[j]),linf=norms[j],own_pgd=int(attacked[j])))
            print(stage,method,since(start),flush=True)
        for route,_ in routes:
            for i,sid in enumerate(data["ids"]):
                preds.append(dict(stage=stage,sample=sid,route=route,label=int(y[i]),
                                  **{n:int(predicted[n,route][i]) for n in METHODS}))
        del data
    for suffix,items in (("scores",rows),("pred",preds),("held",verification),("own_pred",details)):
        write_rows(DOC/f"no_ddim_{suffix}.csv",items)
    atomic_json(DOC/"no_ddim_protocol.json",dict(hashes=hashes,source=json_hash(spec),config=cfg,
                device=device,seed=191050,batch=BATCH,ids=ids,seconds=since(start),
                peak_MiB=gpu_memory(device) if device!="cpu" else None,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(pgd.__file__))}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
