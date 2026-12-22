"""Follow-up controls: new seeds, positive-only matching and spatial rather than pooled teachers."""
import argparse
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from paths import OUT, classifier, file_hash, init, json_hash, read, source, write_once, atomic_json
from data import dev_data, load, save, since, valid
from fit import get_records, sample_pairs, schedule, routes, validate
from models import BATCH, EPOCHS, SEEDS, architecture, protocol
from advpur.research.diffpure.aspect_discrimination.features import encode,unit
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors
from advpur.research.diffpure.aspect_discrimination.objectives import feature_losses,supervised_loss


MORE_SEEDS = tuple(range(8104,8111))
REPEAT = ("near","same","near_free","same_free")
SECONDARY = ("near_pos","same_pos","near_spatial","same_spatial")


def extra_names():
    return ([f"extra_image_{mode}_{seed}" for seed in MORE_SEEDS for mode in REPEAT]
            + [f"extra_image_{mode}_{seed}" for seed in SEEDS for mode in SECONDARY])


def settings(spec):
    return dict(main=json_hash(protocol(spec)),code=file_hash(Path(__file__)),names=extra_names(),
                spatial="layer3 avgpool 4x4 on teacher and query, cosine triplet margin .05",
                positive_only="CE and paired cosine with no same-chip anchor or triplet",
                split="train")


def restore(name,spec,base,device):
    if name not in extra_names():
        raise ValueError(name)
    path = OUT/"extra"/(name+".pt")
    state = load(path,[json_hash(settings(spec)),name])
    net = architecture("image",base,device)
    net.load_state_dict(state["state"])
    net.eval().requires_grad_(False)
    return base,net,file_hash(path)


def spatial_encoder(net, z):
    m = net.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(z)))))
    h3 = m.layer3(m.layer2(m.layer1(h)))
    h4 = m.avgpool(m.layer4(h3)).flatten(1)
    return h4, F.adaptive_avg_pool2d(h3,(4,4)).flatten(1), m.fc(h4)


def objective(mode,h,space,logits,y,ids,teacher,target_map,pairs,epoch):
    if mode in REPEAT:
        return supervised_loss(mode,logits,h,y,ids,teacher,pairs,epoch)[0]
    pos = pairs[mode.split("_")[0]][epoch,ids]
    ce = F.cross_entropy(logits,y)
    if mode.endswith("_pos"):
        return ce+2*(1-(unit(h)*unit(teacher[pos])).sum(1)).mean()
    if not mode.endswith("_spatial"):
        raise ValueError(mode)
    neg = pairs["aligned"][epoch,ids]
    own,positive,disc = feature_losses(space,target_map[ids],target_map[pos],target_map[neg],
                                       pairs["valid"][ids],margin=.05)
    return ce+2*(own+positive+disc)


def run(device):
    init(device,.22)
    spec = source()
    cfg = protocol(spec)
    key = json_hash(settings(spec))
    folder = OUT/"extra"
    write_once(folder/"protocol.json",settings(spec))
    train,val = [dev_data(spec,k) for k in ("train","val")]
    catalog = get_records()
    groups = neighbors(catalog)
    if train["ids"] != [r["sample"] for r in catalog] or train["y"].tolist()!=[r["label"] for r in catalog]:
        raise ValueError("Mismatched teacher/sample IDs")
    base = classifier(spec,device)
    y = train["y"].to(device)
    bank = torch.stack([train[k] for k in routes("image","near")]).to(device)
    with torch.no_grad():
        f = [spatial_encoder(base,z.to(device)) for z in train["raw"].split(64)]
        teacher = torch.cat([v[0] for v in f])
        target_map = torch.cat([v[1] for v in f])
        torch.testing.assert_close(teacher[:64],encode(base,train["raw"][:64].to(device))[0][-1])
    start = time.monotonic()
    for seed in (*MORE_SEEDS,*SEEDS):
        pairs,_ = sample_pairs(catalog,groups,teacher,seed,device)
        plan = schedule(len(y),seed,device)
        for mode in (REPEAT if seed in MORE_SEEDS else SECONDARY):
            name = f"extra_image_{mode}_{seed}"
            path = folder/(name+".pt")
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
                    h,space,logits = spatial_encoder(base,z)
                    loss = objective(mode,h,space,logits,y[ids],ids,teacher,target_map,pairs,epoch)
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
            print(name,counts,since(clock),since(start),flush=True)
    atomic_json(folder/"complete.json",dict(protocol=key,seconds=since(start)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
