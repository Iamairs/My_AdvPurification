"""Second, explicitly exploratory controller fitted to cross-fitted reference failures."""
import sys
import time
from pathlib import Path

import torch

from experiment import (atomic_json, dev_data, file_hash, gpu_memory, json_hash, load, read,
                        save, source, write_rows, paths)
from v3_cache import DEST, OUT, setup
from v3_common import build, centers, gr, t
from v3_observe import fetch, inputs, concat
from v3_learn import events, stats, restore_heads
from v3_folds import folds, identity
from data import valid
from advpur.research.diffpure.aspect_discrimination.chain import ddim

SEED = 811000


@torch.no_grad()
def collect(device):
    setup(device)
    spec = source()
    net,_,_ = build(spec,device,False)
    pur = paths.purifier(spec,device)
    tr,val = (dev_data(spec,k) for k in ("train","val"))
    deep = load(OUT/("features_"+device.replace(":","")+".pt"),
                [json_hash(spec),json_hash(tr["ids"]),device])
    identity_data = [json_hash(spec),file_hash(DEST/"risk_inputs.csv")]
    parts = load(OUT/"risk_inputs.pt",identity_data)
    start = time.monotonic()
    for f,ix,test,_,_ in list(folds(tr))+[("val",None,None,None,None)]:
        path = OUT/f"risk_{f}.pt"
        key = [identity_data,f,SEED,device]
        if valid(path,key):
            continue
        if f=="val":
            model, data, seed = net, val, SEED+5000
        else:
            bank = load(OUT/f"fold_{f}.pt",identity(spec,f,ix,test))
            mean,local = centers(deep[ix],tr["y"][ix],bank["membership"])
            model = gr.Response(net.base,t.TemplateClassifier(bank["weights"]),mean,local).to(device).eval()
            data, seed = tr, SEED+1000*f
        adv = parts[str(f)]["adv"]
        batches = []
        for j in range(0,len(adv),16):
            sl = slice(j,j+16)
            x = adv[sl].to(device)
            y = data["y"][parts[str(f)]["ix"][sl]].to(device)
            torch.manual_seed(seed+j)
            z = ddim(pur,x,torch.randn_like(x))
            record = inputs(model,x,z,y)
            if (record["scores"].argmax(1)==y.cpu()).any():
                raise ValueError("Unexpected correct template")
            batches.append(record)
        save(path,concat(batches),key)
        print(f,len(adv),gpu_memory(device),flush=True)
    atomic_json(DEST/"risk_cache.json",dict(identity=identity_data,device=device,seed=SEED,
                seconds=time.monotonic()-start,peak=gpu_memory(device)))


def train(device):
    setup(device)
    spec = source()
    rec = read(DEST/"risk_cache.json")
    load_risk = lambda k: load(OUT/f"risk_{k}.pt",[rec["identity"],k,SEED,device])
    tr,val = (fetch(spec,device,k) for k in ("train","val"))
    risk = concat([load_risk(k) for k in range(4)])
    extra = load_risk("val")
    x = torch.cat([tr["features"][:,:10],risk["features"]])
    y = torch.cat([events(tr),events(risk)])
    cfg,heads = restore_heads(device)
    rows, models = [], {}
    n = len(tr["label"])
    for ratio in (.25,1.,3.):
        for penalty in (0.,.3):
            torch.manual_seed(640123)
            head = gr.Controller(10,16)
            head.mean.copy_(x.mean(0))
            head.scale.copy_(x.std(0).clamp_min(.01))
            opt = torch.optim.AdamW(head.parameters(), lr=.025,weight_decay=.003)
            for _ in range(180):
                risk_loss = torch.nn.functional.cross_entropy(head(x),y,reduction="none")
                loss = (risk_loss[:n].sum()+ratio*risk_loss[n:].sum())/(n+ratio*(len(y)-n))
                g = head.gain(x[:n]).view(3,-1)
                loss = loss+penalty*(g[1:]-g[:1]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            models[f"r{ratio}_p{penalty}"] = head.to(device).eval().requires_grad_(False)
    base = paths.classifier(spec,device)
    with torch.no_grad():
        for name,head in dict(first=heads[cfg["single"]],**models).items():
            for kind,d,sl in (("clean",val,slice(0,413)),("current",val,slice(413,826)),
                              ("risk",extra,slice(None))):
                v = d["features"][sl].to(device)
                y = d["label"][sl]
                gain = head.gain(v)
                images = gr.blend(d["z"][sl].to(device),d["out"][sl].to(device),gain)
                pred = torch.cat([base(b).argmax(1).cpu() for b in images.split(16)])
                rows.append(dict(name=name,route=kind,n=len(y),correct=int((pred==y).sum()),
                            shrink=int((d["shrink"][sl].argmax(1)==y).sum()),
                            ddim=int((d["logits"][sl].argmax(1)==y).sum()),gain=float(gain.mean()),
                            **stats(head(v).softmax(1).cpu(),events(d)[sl])))
    def criterion(k):
        a,b,c = [r for r in rows if r["name"]==k]
        # At most two lost decisions per route versus v2, then maximize stress rescue.
        return (min(a["correct"]-a["shrink"],b["correct"]-b["shrink"]) >= -2,
                a["correct"]+b["correct"]+c["correct"], -sum(r["brier"] for r in (a,b,c)))
    best = max(models,key=criterion)
    settings = dict(selected=best,code=file_hash(Path(__file__)),seed=640123,
                    data=file_hash(DEST/"risk_cache.json"),events=torch.bincount(events(risk),minlength=3).tolist(),
                    train=len(x),validation=len(extra["label"]))
    save(OUT/"risk_head.pt",models[best].cpu().state_dict(),settings)
    atomic_json(DEST/"risk_head.json",dict(settings=settings,sha256=file_hash(OUT/"risk_head.pt")))
    write_rows(DEST/"risk_validation.csv",rows)
    print(settings,flush=True)


def restore_risk(device):
    meta = read(DEST/"risk_head.json")
    if meta["sha256"]!=file_hash(OUT/"risk_head.pt") or meta["settings"]["code"]!=file_hash(Path(__file__)):
        raise ValueError("Changed risk model")
    head = gr.Controller(10,16)
    head.load_state_dict(load(OUT/"risk_head.pt",meta["settings"]))
    return head.to(device).requires_grad_(False).eval()


if __name__=="__main__":
    collect(sys.argv[1])
    train(sys.argv[1])
