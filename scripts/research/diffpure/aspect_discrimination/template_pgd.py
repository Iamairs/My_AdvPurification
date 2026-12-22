"""Direct gradient evaluation for a deterministic template classifier, no diffusion."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, OUT, atomic_json, file_hash, init, json_hash, read, source, write_once
from data import load, save, since, valid, write_rows
from fixed import scenarios
from report import contrast
from template_bank import SIZE,ROOT,configs,restore,protocol
from template_scores import partitions
from template_verify import SAVE
from advpur.common.attacks import pgd

FOLDER = OUT/"template_direct"
BATCH = 96


def audit(net,x,y):
    z = x[:8].double().detach().requires_grad_(True)
    y = y[:len(z)]
    values = net(z)
    margin = pgd.loss_vector(values,y,"margin")
    g = torch.autograd.grad(margin.sum(),z)[0]
    if not torch.isfinite(g).all() or not (g.flatten(1).norm(dim=1)>0).all():
        raise ValueError("No direct gradient")
    # Central differences away from ties. The rule is affine on each active region.
    direction = g.sign()
    h = 1e-8
    with torch.no_grad():
        hi,lo = [pgd.loss_vector(net(z+a*h*direction),y,"margin") for a in (1,-1)]
        fd = (hi-lo)/(2*h)
        norm = (direction*g).flatten(1).sum(1)
        error = (fd-norm).abs()
    return dict(n=len(z),close=int((error<1e-4).sum()),max_error=float(error.max()))


def evaluate(net,x,y,cfg):
    # Only the central crop can affect the classifier. Padding its update with zero
    # realizes the identical perturbation and score on an unmodified full-sized chip.
    start = time.monotonic()
    k = (128-SIZE)//2
    v = x[:,:,k:k+SIZE,k:k+SIZE].contiguous()
    if not torch.equal(net(x),net(v)):
        raise ValueError("Input crop identity mismatch")
    check = audit(net,v,y)
    base = net(v).argmax(1)
    preds,linf = {"clean":base},{}
    for i,loss in enumerate(("ce","margin")):
        rows,delta = [],[]
        for j in range(0,len(v),BATCH):
            chip = v[j:j+BATCH]
            label = y[j:j+BATCH]
            torch.manual_seed(923000+i*10000+j)
            adv = pgd.pgd_eot(net,chip,label,dict(cfg,loss=loss))
            # Reproject in double precision to avoid tiny float32 budget overruns.
            a = chip.double()
            adv = (a+(adv.double()-a).clamp(-cfg["epsilon"],cfg["epsilon"])).clamp(0,1)
            delta.append((adv-a).abs().flatten(1).amax(1))
            rows.append(net(adv).argmax(1))
        preds[loss] = torch.cat(rows)
        linf[loss] = torch.cat(delta)
        if linf[loss].max()>cfg["epsilon"]+1e-12:
            raise ValueError("Invalid L-infinity budget")
    return dict(preds=preds,linf=linf,check=check,seconds=since(start))


def run():
    init("cpu",.1)
    torch.set_num_threads(6)
    spec = source()
    cfg = dict(norm="linf",epsilon=8/255,step_size=2/255,steps=20,restarts=2,eot=1,random_start=True)
    settings = dict(source=json_hash(protocol(spec)),config=cfg,seed=[923000,933000],
                    batch=BATCH,code={p.name:file_hash(p) for p in (Path(__file__),Path(pgd.__file__))})
    write_once(FOLDER/"protocol.json",settings)
    rows,images,summary = [],[],[]
    for stage in ("test","vv"):
        pack = scenarios(spec,stage)
        y,ids = pack["y"],pack["ids"]
        groups = partitions(stage,ids,y,spec)
        hits = defaultdict(list)
        for name in configs():
            net,digest = restore(name,spec,"cpu")
            path = FOLDER/stage/(name+".pt")
            key = [json_hash(settings),digest,json_hash(ids)]
            if not valid(path,key):
                record = evaluate(net,pack["raw"],y,cfg)
                save(path,record,key)
            item = load(path,key)
            audit_key = [json_hash(read(DOC/"box_protocol.json")),stage,name,
                         file_hash(ROOT/(name+".pt")),json_hash(ids)]
            proof = load(SAVE/stage/(name+".pt"),audit_key)["rows"]
            if ids!=[r["sample"] for r in proof]:
                raise ValueError("Wrong certificate IDs")
            protected = torch.tensor([r["status"]=="robust" for r in proof])
            v = {k:h==y for k,h in item["preds"].items()}
            joint = torch.stack(list(v.values())).all(0)
            if (protected & ~joint).any():
                raise ValueError("Direct PGD disagrees with an established lower bound")
            hits[name.split("_")[0]].append(joint.numpy())
            summary.append(dict(stage=stage,bank=name,n=len(y),
                                **{k:int(h.sum()) for k,h in v.items()},joint=int(joint.sum()),
                                seconds=item["seconds"],**{"fd_"+k:u for k,u in item["check"].items()}))
            print(stage,name,summary[-1],flush=True)
            for i,sid in enumerate(ids):
                images.append(dict(stage=stage,bank=name,sample=sid,label=int(y[i]),
                                   **{k:int(u[i]) for k,u in item["preds"].items()},
                                   linf=max(float(u[i]) for u in item["linf"].values())))
        for subset,m in groups:
            for bank,group in hits.items():
                a = np.stack(group)[:,m]
                rows.append(dict(stage=stage,subset=subset,bank=bank,seeds=len(a),
                                 accuracy=round(float(a.mean()*100),4),
                                 **contrast(a,hits["angle"][0][m])))
    write_rows(DOC/"template_pgd.csv",summary)
    write_rows(DOC/"template_pgd_groups.csv",rows)
    write_rows(DOC/"template_pgd_images.csv",images)
    atomic_json(DOC/"template_pgd_protocol.json",settings)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
