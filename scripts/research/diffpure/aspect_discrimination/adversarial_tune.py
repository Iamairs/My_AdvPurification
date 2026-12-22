"""Matched one-pass continuation using either bare-classifier or direct DDIM inputs."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import time

import torch

from paths import (OUT, atomic_json, classifier, file_hash, init, json_hash, purifier,
                   read, source, write_once)
from data import dev_data, gpu_memory, load, save, since, valid, write_rows
from fit import get_records, sample_pairs, validate
from models import architecture, protocol, trained
from advpur.common.attacks import pgd
from advpur.research.diffpure.aspect_discrimination import chain
from advpur.research.diffpure.aspect_discrimination.features import encode
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors
from advpur.research.diffpure.aspect_discrimination.objectives import supervised_loss

ROOT = OUT/"tune"
MODES = ("near","same","ce")
KINDS = ("image","clf")
SOURCES = ("bare","chain")
BATCH = 20
SEED = 8101


def names(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    return [f"tune_{kind}_{source}_{mode}_{SEED}" for source in SOURCES for mode in MODES]


def config(spec,kind):
    initial = {m:file_hash(OUT/"models"/f"{kind}_{m}_{SEED}.pt") for m in MODES}
    inner = dict(norm="linf",epsilon=8/255,step_size=4/255,steps=3,restarts=1,
                 eot=2,random_start=True,loss="ce")
    return dict(main=json_hash(protocol(spec)),names=names(kind),initial=initial,
                seed=SEED,order=48101,pairs=58101,search=681010,outer=781010,inner=inner,
                epoch=1,kind=kind,batch=BATCH,lr=.0003 if kind=="image" else .00001,
                weight_decay=.0001,minimum_fraction=.1,optimizer="AdamW",clip=5.,
                views=["clean","attacked"],edit_weight=.05,full_input_gradient=True,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(chain.__file__),Path(pgd.__file__))})


def restore(name,spec,base,device):
    kind = name.split("_")[1]
    if name not in names(kind):
        raise ValueError(name)
    path = ROOT/(name+".pt")
    payload = load(path,[json_hash(config(spec,kind)),name])
    net = architecture(kind,base,device)
    net.load_state_dict(payload["state"])
    net.eval().requires_grad_(False)
    if kind=="image":
        return base,net,file_hash(path)
    return net,None,file_hash(path)


def plan(size,cfg):
    gen = torch.Generator().manual_seed(cfg["order"])
    order = torch.randperm(size,generator=gen)
    return order.split(cfg["batch"])


def attack_and_observe(pur,base,net,kind,target,raw,y,cfg,j):
    """Only the outer, frozen DDIM feature generation is detached."""
    if target not in SOURCES or kind not in KINDS:
        raise ValueError((target,kind))
    net.eval().requires_grad_(False)
    defense = chain.Pipeline(pur,net if kind=="clf" else base,
                             adapter=net if kind=="image" else None).eval()
    torch.manual_seed(cfg["search"]+j)
    adv = pgd.pgd_eot(defense if target=="chain" else base,raw,y,cfg["inner"])
    delta = (adv-raw).abs().flatten(1).amax(1)
    if (not torch.isfinite(adv).all() or adv.min()<0 or adv.max()>1
            or delta.max()>cfg["inner"]["epsilon"]+2e-6):
        raise ValueError("Invalid train input")
    # Use new outer randomness, coupled across the clean and attacked views.
    with torch.no_grad():
        torch.manual_seed(cfg["outer"]+j)
        noise = torch.randn_like(raw)
        endpoints = torch.cat([chain.ddim(pur,x,noise) for x in (raw,adv)])
        if not torch.isfinite(endpoints).all():
            raise ValueError("Nonfinite DDIM endpoints")
    net.requires_grad_(True)
    return endpoints,delta


def fit_one(spec,pur,base,train,val,teacher,pairs,cfg,mode,target,device,smoke):
    kind = cfg["kind"]
    name = f"tune_{kind}_{target}_{mode}_{SEED}"
    key = [json_hash(cfg),name]
    path = ROOT/(name+".pt")
    if not smoke and valid(path,key):
        print("verified",name,flush=True)
        return
    model,adapter = trained(spec,base,kind,mode,SEED,device)
    net = model if kind=="clf" else adapter
    if any(p.requires_grad for p in base.parameters()) or any(p.requires_grad for p in pur.parameters()):
        raise ValueError("Unfrozen shared backbone")
    batches = plan(len(train["y"]),cfg)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches),eta_min=cfg["lr"]*cfg["minimum_fraction"])
    check = ROOT/"partial"/(name+".pt")
    logs = []
    if not smoke and valid(check,key):
        state = load(check,key)
        net.load_state_dict(state["state"])
        opt.load_state_dict(state["optimizer"])
        sch.load_state_dict(state["scheduler"])
        logs = state["logs"]
        if [r["batch"] for r in logs]!=list(range(len(logs))) or sch.last_epoch!=len(logs):
            raise ValueError("Inconsistent resume position")
        print("resume",name,len(logs),flush=True)
    for j,index in enumerate(batches):
        if j<len(logs):
            continue
        clock = time.monotonic()
        raw,y = train["raw"][index].to(device),train["y"][index].to(device)
        opt.zero_grad(set_to_none=True)
        endpoints,delta = attack_and_observe(pur,base,net,kind,target,raw,y,cfg,j)
        ids = index.to(device).repeat(2)
        z = net(endpoints) if kind=="image" else endpoints
        h,logits = encode(base if kind=="image" else net,z)
        loss,terms = supervised_loss(mode,logits,h[-1],y.repeat(2),ids,teacher,pairs,0)
        edit = ((z-endpoints)*255/8).square().mean()
        loss = loss+cfg["edit_weight"]*edit
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sch.step()
        hits = (logits.detach().argmax(1)==y.repeat(2)).view(2,-1).sum(1)
        row = dict(method=name,batch=j,n=len(y),lr=lr,linf=float(delta.max()),loss=float(loss.detach()),
                   ce=float(terms[0]),own=float(terms[1]),positive=float(terms[2]),triplet=float(terms[3]),
                   edit=float(edit.detach()),grad=float(norm),clean=int(hits[0]),attacked=int(hits[1]),
                   seconds=since(clock),peak=gpu_memory(device),indices=json_hash(index.tolist()))
        if row["grad"]<=0 or not math.isfinite(row["loss"]):
            raise ValueError("Inactive or nonfinite training batch")
        logs.append(row)
        if smoke:
            print("smoke",row,flush=True)
            return
        if j%5==0 or j==len(batches)-1:
            save(check,dict(state=net.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),logs=logs),key)
            atomic_json(ROOT/f"progress_{kind}_{target}.json",dict(last=row,done=j+1,total=len(batches),
                             elapsed=round(sum(r["seconds"] for r in logs),2)))
            print(name,j+1,len(batches),row["seconds"],round(row["loss"],4),row["peak"],flush=True)
    if sum(r["n"] for r in logs)!=len(train["y"]):
        raise ValueError("Partial epoch")
    counts = validate(kind,net.eval(),base,val,device)
    save(path,dict(state=net.cpu().state_dict(),validation=counts,logs=logs),key)
    print("done",name,counts,flush=True)


def run(args):
    device = args.device
    init(device,.36)
    spec = source()
    cfg = config(spec,args.kind)
    prefix = ROOT/args.kind
    if not args.smoke:
        write_once(prefix/"protocol.json",cfg)
    records = get_records()
    train,val = [dev_data(spec,k) for k in ("train","val")]
    if (train["ids"]!=[r["sample"] for r in records] or train["y"].tolist()!=[r["label"] for r in records]
            or set(train["ids"]).intersection(val["ids"])):
        raise ValueError("Training ID mismatch or validation overlap")
    base,pur = classifier(spec,device),purifier(spec,device)
    with torch.no_grad():
        teacher = torch.cat([encode(base,x.to(device))[0][-1] for x in train["raw"].split(64)])
    pairs,rows = sample_pairs(records,neighbors(records),teacher,cfg["pairs"],device)
    if not args.smoke:
        write_rows(prefix/"pairs.csv",rows)
    for target in args.sources:
        for mode in args.modes:
            fit_one(spec,pur,base,train,val,teacher,pairs,cfg,mode,target,device,args.smoke)
    key = json_hash(cfg)
    if not args.smoke and all(valid(ROOT/(n+".pt"),[key,n]) for n in names(args.kind)):
        atomic_json(prefix/"complete.json",dict(protocol=key,peak=gpu_memory(device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--kind",choices=KINDS,default="image")
    p.add_argument("--sources",nargs="+",choices=SOURCES,default=SOURCES)
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args())
