"""Fit rescue/harm models from out-of-fold events. Select on validation only."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiment import atomic_json, file_hash, init, json_hash, load, read, save, source, write_rows
from v3_cache import DEST, OUT
from v3_observe import fetch
from v3_common import gr

DIMS = {"A":3, "AB":6, "ABC":10, "ABCD":12}
SEED = 640123


def events(pack):
    orig = pack["logits"].argmax(1)==pack["label"]
    after = pack["proposal"].argmax(1)==pack["label"]
    return (~orig & after).long()+2*(orig & ~after).long()


def stats(p,y):
    correct = F.one_hot(y,3).float()
    r = dict(brier=float((p-correct).square().sum(1).mean()))
    for i,k in ((1,"rescue"),(2,"harm")):
        mask = y==i
        detect = p.argmax(1)==i
        tp = int((mask & detect).sum())
        bins = (p[:,i]*10).long().clamp_max(9)
        ece = sum(float(((p[:,i]-mask.float())*(bins==b)).mean().abs()) for b in range(10))
        r.update({k:int(mask.sum()),k+"_precision":tp/int(detect.sum()) if detect.any() else "",
                  k+"_recall":tp/int(mask.sum()) if mask.any() else "",k+"_ece":ece})
    return r


def train_head(data,dim,hidden,penalty):
    torch.manual_seed(SEED)
    head = gr.Controller(dim,hidden)
    v = data["features"]
    head.mean.copy_(v[:,:dim].mean(0))
    head.scale.copy_(v[:,:dim].std(0).clamp_min(.01))
    y = events(data)
    opt = torch.optim.AdamW(head.parameters(), lr=.025, weight_decay=.003)
    for _ in range(180):
        risk = F.cross_entropy(head(v),y)
        if penalty:
            gain = head.gain(v).reshape(3,-1)
            risk = risk+penalty*(gain[1:]-gain[:1]).square().mean()
        opt.zero_grad(set_to_none=True)
        risk.backward()
        opt.step()
    return head.eval().requires_grad_(False)


def fuse(scores,logits,weight,temp):
    return torch.lerp((logits/2).softmax(1),(scores/temp).softmax(1),weight[:,None])


def fit(device):
    init("cpu",.1)
    spec = source()
    tr,val = (fetch(spec,device,k) for k in ("train","val"))
    n = len(val["label"])//3
    if n!=413 or len(tr["label"])!=7002:
        raise ValueError("Unexpected event count")
    rows, curves, folds, models = [], [], [], {}
    v = val["features"][:2*n]
    y = events(val)[:2*n]
    for name,dim in DIMS.items():
        for hidden in (0,16):
            for penalty in (0.,.3):
                key = f"{name}_{hidden}_{penalty}"
                head = train_head(tr,dim,hidden,penalty)
                models[key] = dict(state=head.state_dict(),dim=dim,hidden=hidden)
                p = head(v).softmax(1)
                gain = head.gain(v)
                r = dict(name=key,inputs=name,hidden=hidden,penalty=penalty,
                         train=stats(head(tr["features"]).softmax(1),events(tr))["brier"],
                         gain_mean=float(gain.mean()),gain_std=float(gain.std()),
                         gain_shift=float((gain[:n]-gain[n:]).abs().mean()),**stats(p,y))
                rows.append(r)
                order = (p[:,1]-p[:,2]).argsort(descending=True)
                for coverage in (.25,.5,.75,1.):
                    use = y[order[:round(len(y)*coverage)]]
                    curves.append(dict(name=key,coverage=coverage,n=len(use),saved=int((use==1).sum()),
                                       harmed=int((use==2).sum()),net=int((use==1).sum()-(use==2).sum())))
    # D uses two draws. Keep it as a separate matched-cost control.
    for scope in (["A"],["AB","ABC"],["ABCD"]):
        best = min((r for r in rows if r["inputs"] in scope),key=lambda r:r["brier"])
        folds.append(best["name"])
    stand = min((r for r in rows if r["name"] in folds[:2]),key=lambda r:r["brier"])
    soft = []
    for temp in (.05,.075,.15,.3):
        for gain in (.25,.5,.75):
            p = fuse(val["scores"][:2*n],val["logits"][:2*n],v.new_full((2*n,),gain),temp)
            labels = val["label"][:2*n]
            soft.append(dict(temp=temp,gain=gain,n=2*n,correct=int((p.argmax(1)==labels).sum()),
                             nll=float(F.nll_loss(p.clamp_min(1e-20).log(),labels))))
    selected = min(soft,key=lambda r:r["nll"])
    settings = dict(events=json_hash(read(DEST/"events.json")),code=file_hash(Path(__file__)),
                    seed=SEED,train_events=torch.bincount(events(tr),minlength=3).tolist(),
                    validation_events=torch.bincount(y,minlength=3).tolist(),heads=folds,
                    single=stand["name"],soft=selected)
    save(OUT/"heads.pt",models,settings)
    atomic_json(DEST/"heads.json",dict(settings=settings,sha256=file_hash(OUT/"heads.pt")))
    write_rows(DEST/"heads.csv",rows)
    write_rows(DEST/"coverage.csv",curves)
    write_rows(DEST/"calibration.csv",soft)
    print(settings,flush=True)


def restore_heads(device):
    meta = read(DEST/"heads.json")
    cfg = meta["settings"]
    if (meta["sha256"]!=file_hash(OUT/"heads.pt") or cfg["events"]!=json_hash(read(DEST/"events.json"))
            or cfg["code"]!=file_hash(Path(__file__))):
        raise ValueError("Unmatched controllers")
    packed = load(OUT/"heads.pt",cfg)
    heads = {}
    for key in cfg["heads"]:
        record = packed[key]
        head = gr.Controller(record["dim"],record["hidden"])
        head.load_state_dict(record["state"])
        heads[key] = head.to(device).eval().requires_grad_(False)
    return cfg, heads


if __name__=="__main__":
    fit(sys.argv[1])
