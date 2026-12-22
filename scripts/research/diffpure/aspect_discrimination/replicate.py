"""Apply the two fixed secondary objectives to the seven independent training seeds."""
import argparse
import math
from pathlib import Path
import time

import torch

from paths import OUT, atomic_json, classifier, file_hash, init, json_hash, source, write_once
from data import dev_data, gpu_memory, load, save, since, valid
from extra import MORE_SEEDS, SECONDARY, objective, settings, spatial_encoder
from fit import get_records, routes, sample_pairs, schedule, validate
from models import BATCH, EPOCHS, architecture, protocol
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors

ROOT = OUT/"replica"


def names():
    return [f"replica_image_{mode}_{seed}" for seed in MORE_SEEDS for mode in SECONDARY]


def config(spec):
    return dict(parent=json_hash(settings(spec)),code=file_hash(Path(__file__)),names=names())


def restore(name,spec,base,device):
    if name not in names():
        raise ValueError(name)
    path = ROOT/(name+".pt")
    saved = load(path,[json_hash(config(spec)),name])
    net = architecture("image",base,device)
    net.load_state_dict(saved["state"])
    return base,net.eval().requires_grad_(False),file_hash(path)


def run(device):
    init(device,.15)
    spec = source()
    cfg = protocol(spec)
    key = json_hash(config(spec))
    write_once(ROOT/"protocol.json",config(spec))
    start = time.monotonic()
    train,val = [dev_data(spec,k) for k in ("train","val")]
    records = get_records()
    if (train["ids"]!=[r["sample"] for r in records] or train["y"].tolist()!=[r["label"] for r in records]
            or set(train["ids"]).intersection(val["ids"])):
        raise ValueError("Train catalog or split changed")
    groups = neighbors(records)
    base = classifier(spec,device)
    y = train["y"].to(device)
    bank = torch.stack([train[k] for k in routes("image","near")]).to(device)
    with torch.no_grad():
        h = [spatial_encoder(base,v.to(device)) for v in train["raw"].split(64)]
        teacher = torch.cat([v[0] for v in h])
        target_map = torch.cat([v[1] for v in h])
    for seed in MORE_SEEDS:
        pairs,_ = sample_pairs(records,groups,teacher,seed,device)
        plan = schedule(len(y),seed,device)
        for mode in SECONDARY:
            name = f"replica_image_{mode}_{seed}"
            path = ROOT/(name+".pt")
            if valid(path,[key,name]):
                continue
            torch.manual_seed(seed)
            net = architecture("image",base,device)
            lr = cfg["lr"]["image"]
            opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg["weight_decay"])
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*math.ceil(len(y)/BATCH),
                                                             eta_min=lr*cfg["minimum_fraction"])
            clock = time.monotonic()
            logs = []
            for epoch,(order,offset) in enumerate(plan):
                losses = []
                for ids in order.split(BATCH):
                    x = bank[offset[ids]%len(bank),ids]
                    opt.zero_grad(set_to_none=True)
                    z = net(x)
                    vec,space,logits = spatial_encoder(base,z)
                    loss = objective(mode,vec,space,logits,y[ids],ids,teacher,target_map,pairs,epoch)
                    loss = loss+cfg["edit_weight"]*((z-x)*255/8).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    sch.step()
                    losses.append(loss.detach())
                logs.append(float(torch.stack(losses).mean()))
                if not math.isfinite(logs[-1]):
                    raise ValueError("Invalid loss")
            counts = validate("image",net,base,val,device)
            save(path,dict(state=net.cpu().state_dict(),loss=logs,validation=counts,seconds=since(clock)),[key,name])
            print(name,counts,since(clock),since(start),gpu_memory(device),flush=True)
    atomic_json(ROOT/"complete.json",dict(protocol=key,seconds=since(start),peak=gpu_memory(device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
