"""Train fixed-budget single-chip adapter and classifier-domain controls on train only."""
import argparse
import csv
import math
import time

import numpy as np
import torch

from paths import DOC, OUT, init, json_hash, read, source, classifier, write_once, atomic_json
from data import dev_data, gpu_memory, save, since, valid, write_rows
from models import SEEDS, MODES, BATCH, EPOCHS, architecture, protocol, run_id
from advpur.research.diffpure.aspect_discrimination.features import encode
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors, pair_choices, distance
from advpur.research.diffpure.aspect_discrimination.objectives import supervised_loss


def get_records():
    with (DOC/"soc_angles.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    for r in records:
        r.update(label=int(r["label"]),depression=float(r["depression"]),az=float(r["az"]))
    if json_hash(records) != read(OUT/"catalog.json")["ids_hash"]:
        raise ValueError("Unexpected angle catalog")
    return [r for r in records if r["split"]=="train"]


def sample_pairs(records, groups, anchors, seed, device):
    pairs = pair_choices(groups,anchors.cpu().numpy(),EPOCHS,seed)
    active = pairs["valid"]
    if not active.all():
        raise ValueError("Expected full angular pairing coverage in SOC")
    az = np.array([r["az"] for r in records])
    y = np.array([r["label"] for r in records])
    rows = []
    for key in groups:
        idx = pairs[key]
        angles = distance(az[idx],az[None])
        if (np.any(idx==np.arange(len(y))[None]) or
                not np.all((y[idx]==y[None]) == (key in ("near","same")))):
            raise ValueError("Invalid pair labels")
        rows.append(dict(seed=seed,kind=key,count=idx.size,mean=float(angles.mean()),
                         median=float(np.median(angles)),max=float(angles.max()),
                         sha256=json_hash(idx.tolist())))
    return {k:torch.as_tensor(v,device=device) for k,v in pairs.items()},rows


def schedule(n, seed, device):
    gen = torch.Generator().manual_seed(seed+10000)
    offsets = torch.randint(24,(n,),generator=gen)
    return [(torch.randperm(n,generator=gen).to(device),(offsets+epoch).to(device))
            for epoch in range(EPOCHS)]


def routes(kind,mode):
    if mode=="raw":
        return ["raw"]
    if mode=="clean":
        return ["raw","clean","raw","clean_2"]
    if kind=="clf":
        return ["raw","clean","old","current","raw","clean_2","old_2","current_2"]
    return ["clean","old","current","clean_2","old_2","current_2"]


@torch.no_grad()
def validate(kind, net, base, val, device):
    rows = {}
    for route in ("raw","clean","old","current"):
        hits = []
        # "raw" on image runs is a supplemental, off-distribution adapter diagnostic.
        for x,y in zip(val[route].split(64),val["y"].split(64)):
            x = x.to(device)
            logits = net(x) if kind=="clf" else base(net(x))
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite validation")
            hits.append(logits.argmax(1).cpu()==y)
        rows[route]=int(torch.cat(hits).sum())
    return rows


def fit_one(kind,mode,seed,train,val,base,teacher,choices,plan,device,cfg,smoke):
    name = run_id(kind,mode,seed)
    key = [json_hash(cfg),name]
    path = OUT/"models"/(name+".pt")
    if not smoke and valid(path,key):
        print("verified",name)
        return
    torch.manual_seed(seed)
    net = architecture(kind,base,device)
    lr = cfg["lr"][kind]
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg["weight_decay"])
    steps = EPOCHS*math.ceil(len(train["y"])/BATCH)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*cfg["minimum_fraction"])
    views = routes(kind,mode)
    bank_index = torch.as_tensor([train["names"].index(v) for v in views], device=device)
    clock = time.monotonic()
    rows = []
    for epoch,(order,offset) in enumerate(plan):
        history = []
        for j,ids in enumerate(order.split(BATCH)):
            if smoke and j==3:
                break
            y = train["y"][ids]
            x = train["bank"][bank_index[offset[ids]%len(views)],ids]
            raw = train["bank"][0,ids]
            opt.zero_grad(set_to_none=True)
            z = net(x) if kind=="image" else x
            encoder = base if kind=="image" else net
            if mode=="supcon":
                hs,logits = encode(encoder, torch.cat([z,net(raw) if kind=="image" else raw]))
                h, raw_h = hs[-1].chunk(2)
                logits = logits[:len(ids)]
            else:
                hs,logits = encode(encoder,z)
                h,raw_h = hs[-1],None
            loss, terms = supervised_loss(mode,logits,h,y,ids,teacher,choices,epoch,raw_h)
            cost = ((z-x)*255/8).square().mean()
            loss = loss+cfg["edit_weight"]*cost
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            sch.step()
            history.append(torch.cat((terms,torch.stack((cost.detach(),loss.detach(),norm)))))
        stats = torch.stack(history).mean(0).tolist()
        if not np.isfinite(stats).all() or stats[-1]<=0:
            raise ValueError(f"Invalid training for {name}")
        row = dict(name=name, epoch=epoch+1,**dict(zip(("ce","own","pos","disc","cost","total","grad"),stats)))
        rows.append(row)
        if smoke or epoch+1 in (1,6,EPOCHS):
            print(name,epoch+1,"loss",round(row["total"],4),"grad",round(row["grad"],4),
                  "seconds",since(clock),"MiB",gpu_memory(device),flush=True)
        if smoke:
            return
    counts = validate(kind,net,base,val,device)
    print(name,counts,flush=True)
    state = dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                 history=rows,validation=counts,seconds=since(clock),name=name)
    save(path,state,key)


def main(args):
    init(args.device,.38)
    spec = source()
    cfg = protocol(spec)
    if not args.smoke:
        write_once(OUT/"models"/"protocol.json",cfg)
    train,val = [dev_data(spec,s) for s in ("train","val")]
    catalog = get_records()
    if (train["ids"]!=[r["sample"] for r in catalog]
            or train["y"].tolist()!=[r["label"] for r in catalog]
            or set(train["ids"]) & set(val["ids"])):
        raise ValueError("Training order or split mismatch")
    base = classifier(spec,args.device)
    names = ["raw","clean","old","current","clean_2","old_2","current_2"]
    bank = torch.stack([train[k] for k in names]).to(args.device)
    train = dict(y=train["y"].to(args.device), bank=bank,names=names)
    with torch.no_grad():
        teacher = torch.cat([encode(base,x)[0][-1] for x in bank[0].split(64)])
    groups = neighbors(catalog)
    for seed in args.seeds:
        choices, rows = sample_pairs(catalog,groups,teacher,seed,args.device)
        if not args.smoke:
            write_rows(OUT/f"pairing_{seed}.csv",rows)
        plan = schedule(len(catalog),seed,args.device)
        for kind in args.kinds:
            for mode in args.modes or MODES[kind]:
                fit_one(kind,mode,seed,train,val,base,teacher,choices,plan,args.device,cfg,args.smoke)
    if not args.smoke and args.kinds==list(MODES) and not args.modes and args.seeds==list(SEEDS):
        atomic_json(OUT/"models"/"complete.json",dict(protocol=json_hash(cfg),peak=gpu_memory(args.device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--kinds",nargs="+",choices=list(MODES),default=list(MODES))
    p.add_argument("--modes",nargs="+",choices=list(MODES["clf"]))
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
