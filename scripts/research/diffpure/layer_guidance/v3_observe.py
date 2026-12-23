"""Cross-fitted training inputs and paired validation features. No test data in selection."""
import sys
import time
from pathlib import Path

import torch

from experiment import (atomic_json, dev_data, file_hash, gpu_memory, json_hash, load, read,
                        save, source, write_rows)
from data import valid
from v3_cache import DEST, OUT, setup, cached, BS
from v3_common import build, centers, gr, t
from v3_folds import folds, identity, N


def inputs(net,x,z,y):
    out = net.direction(x,z)
    features, logits, scores = net.observe(x,z,out)
    proposal = net.base(out)
    data = dict(features=features, logits=logits, scores=scores, proposal=proposal, label=y,
                shrink=net.base(gr.blend(z,out,features[:,1])), z=z, out=out)
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite observation")
    return {k:v.cpu() for k,v in data.items()}


def concat(parts):
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}


def pair(batch):
    a,b = batch
    q,r = ((v["logits"]/2).softmax(1) for v in batch)
    disagreement = (q-r).square().sum(1)
    agreement = (q.argmax(1)==r.argmax(1)).float()
    a["features"] = torch.cat([a["features"],disagreement[:,None],agreement[:,None]],1)
    a["average"] = (a["logits"]+b["logits"])*.5
    return a


def split_key(spec,device):
    return dict(source=json_hash(spec),device=device,code=file_hash(Path(__file__)),
                module=file_hash(Path(gr.__file__)),folds=file_hash(DEST/"folds.csv"),
                val=file_hash(DEST/"cache_val.json"))


def fetch(spec,device,split):
    return load(OUT/(split+"_events.pt"),[split_key(spec,device),split])


@torch.no_grad()
def run(device):
    setup(device)
    spec = source()
    net,_,_ = build(spec,device,False)
    tr = dev_data(spec,"train")
    deep = load(OUT/("features_"+device.replace(":","")+".pt"),
                [json_hash(spec),json_hash(tr["ids"]),device])
    cfg = split_key(spec,device)
    start = time.monotonic()
    fields = ("clean","current","old")
    parts, order = [],[]
    for f,ix,test,_,_ in folds(tr):
        bank = load(OUT/f"fold_{f}.pt", identity(spec,f,ix,test))
        mean,local = centers(deep[ix],tr["y"][ix],bank["membership"])
        head = gr.Response(net.base,t.TemplateClassifier(bank["weights"]),mean,local).to(device).eval()
        path = OUT/f"events_fold{f}.pt"
        key = [cfg,f]
        if not valid(path,key):
            rows = []
            for name in fields:
                for block in test.split(32):
                    x = tr["raw" if name=="clean" else "raw_"+name][block].to(device)
                    y = tr["y"][block].to(device)
                    views = [inputs(head,x,tr[k][block].to(device),y) for k in (name,name+"_2")]
                    a = pair(views)
                    rows.append({k:v for k,v in a.items() if k not in ("z","out")})
            save(path,concat(rows),key)
        subset = load(path,key)
        parts.append(subset)
        order.extend([i+len(tr["ids"])*j for j in range(len(fields)) for i in test.tolist()])
        print(f,"elapsed",round(time.monotonic()-start,1),flush=True)
    if sorted(order)!=list(range(3*len(tr["ids"]))):
        raise ValueError("Cross-fitting order broken")
    perm = torch.tensor(order).argsort()
    train = {k:v[perm] for k,v in concat(parts).items()}
    if not torch.equal(train["label"],tr["y"].repeat(3)):
        raise ValueError("Labels misaligned")
    save(OUT/"train_events.pt",train,[cfg,"train"])
    val = dev_data(spec,"val")
    cache = list(cached(spec,"val",val))
    parts, details = [], []
    for name in fields:
        for j,b in cache:
            sl = slice(j,j+BS)
            x = val["raw" if name=="clean" else "raw_"+name][sl].to(device)
            y = val["y"][sl].to(device)
            slot = int(name!="clean")
            if name=="old":
                # Old attacks have only one archived endpoint, excluded from two-draw selection.
                a = inputs(net,x,val[name][sl].to(device),y)
                parts.append(pair([a,a]))
                continue
            views = [inputs(net,x,z.to(device),y) for z in b["z"][:,slot]]
            preds = {k:torch.stack([v[k].argmax(1) for v in views]) for k in ("logits","proposal","shrink")}
            for i,sid in enumerate(b["ids"]):
                r = dict(sample=sid,route=name,label=int(y[i]))
                for k,v in preds.items():
                    r[k+"_correct"] = int((v[:,i]==r["label"]).sum())
                    r[k+"_changes"] = 8-int(torch.bincount(v[:,i]).max())
                    r[k+"_vote"] = int(torch.stack([a[k][i] for a in views]).mean(0).argmax())
                details.append(r)
            parts.append(pair(views[:2]))
    valset = concat(parts)
    if not torch.equal(valset["label"],val["y"].repeat(3)):
        raise ValueError("Validation misaligned")
    save(OUT/"val_events.pt",valset,[cfg,"val"])
    write_rows(DEST/"noise_images.csv",details)
    summary = []
    for name in fields[:2]:
        selected = [r for r in details if r["route"]==name]
        for k in ("logits","proposal","shrink"):
            summary.append(dict(route=name,method=k,n=len(selected),
                           correct_draws=sum(r[k+"_correct"] for r in selected),
                           unstable=sum(r[k+"_changes"]>0 for r in selected),
                           correct_mean_logits=sum(r[k+"_vote"]==r["label"] for r in selected)))
    write_rows(DEST/"noise.csv",summary)
    atomic_json(DEST/"events.json",dict(**cfg,seconds=time.monotonic()-start,
                peak=gpu_memory(device) if device!="cpu" else 0))
    print(summary,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
