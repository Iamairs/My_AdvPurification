"""Remove CE only, with matched own and pairwise cosine/triplet terms and image cost."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import time

import torch

from paths import OUT, atomic_json, classifier, file_hash, init, json_hash, read, source, write_once
from data import dev_data, gpu_memory, load, save, since, valid
from extra import settings, spatial_encoder
from fit import get_records, routes, sample_pairs, schedule, validate
from models import BATCH, EPOCHS, SEEDS, architecture, protocol
from report import csv_rows
from advpur.research.diffpure.aspect_discrimination.features import unit
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors
from advpur.research.diffpure.aspect_discrimination.objectives import feature_losses

ROOT = OUT/"feature"
MARGINS = {"l4":.2,"l3s":.05}
MODES = ("near","same","self")


def names():
    return [f"feature_image_{layer}_{mode}_{s}" for s in SEEDS for layer in MARGINS for mode in MODES]


def config(spec):
    return dict(parent=json_hash(settings(spec)),code=file_hash(Path(__file__)),names=names(),
                class_weight=0.,feature_weight=2.,margins=MARGINS)


def restore(name,spec,base,device):
    if name not in names():
        raise ValueError(name)
    path = ROOT/(name+".pt")
    saved = load(path,[json_hash(config(spec)),name])
    net = architecture("image",base,device)
    net.load_state_dict(saved["state"])
    return base,net.eval().requires_grad_(False),file_hash(path)


def criterion(mode,h,ref,idx,pairs,epoch,margin):
    if mode=="self":
        return 2*(1-(unit(h)*unit(ref[idx])).sum(1)).mean()
    if mode not in ("near","same"):
        raise ValueError(mode)
    pos = pairs[mode][epoch,idx]
    neg = pairs["aligned"][epoch,idx]
    own,positive,disc = feature_losses(h,ref[idx],ref[pos],ref[neg],pairs["valid"][idx],margin)
    return 2*(own+positive+disc)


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
    bank = torch.stack([train[k] for k in routes("image","near")]).to(device)
    with torch.no_grad():
        h = [spatial_encoder(base,v.to(device)) for v in train["raw"].split(64)]
        teacher = {layer:torch.cat([v[i] for v in h]) for i,layer in enumerate(MARGINS)}
    for seed in SEEDS:
        pairs,stats = sample_pairs(records,groups,teacher["l4"],seed,device)
        if [r["sha256"] for r in stats]!=[r["sha256"] for r in csv_rows(OUT/f"pairing_{seed}.csv")]:
            raise ValueError("Different training pairs")
        plan = schedule(len(records),seed,device)
        for i,(layer,margin) in enumerate(MARGINS.items()):
            for mode in MODES:
                name = f"feature_image_{layer}_{mode}_{seed}"
                path = ROOT/(name+".pt")
                if valid(path,[key,name]):
                    continue
                torch.manual_seed(seed)
                net = architecture("image",base,device)
                lr = cfg["lr"]["image"]
                opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg["weight_decay"])
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*math.ceil(len(records)/BATCH),
                                                                 eta_min=lr*cfg["minimum_fraction"])
                clock = time.monotonic()
                logs = []
                for epoch,(order,offset) in enumerate(plan):
                    losses = []
                    for ids in order.split(BATCH):
                        x = bank[offset[ids]%len(bank),ids]
                        opt.zero_grad(set_to_none=True)
                        z = net(x)
                        vec = spatial_encoder(base,z)[i]
                        loss = criterion(mode,vec,teacher[layer],ids,pairs,epoch,margin)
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
