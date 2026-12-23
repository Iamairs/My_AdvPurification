"""Shared readers for the registered experiments."""
from pathlib import Path
import torch

from experiment import (atomic_json, dev_data, encode, file_hash, json_hash, load, paths, read,
                        restore, save, source, unit, write_rows)
from improve_bank import restore_selected, t
from audit_transport_geometry import mobile_classifier
from v3_cache import DEST, OUT
from advpur.research.diffpure import guidance_response as gr


@torch.no_grad()
def training_features(net,tr,device):
    return torch.cat([encode(net,b.to(device))[0][-1].cpu() for b in tr["raw"].split(32)])


def centers(deep,y,slots):
    group = torch.nn.functional.one_hot(y*24+slots,240).float()
    if group.sum(0).min()<1:
        raise ValueError("Empty slot")
    local = ((group.T @ deep)/group.sum(0)[:,None]).view(10,24,-1)
    global_mean = torch.stack([deep[y==c].mean(0) for c in range(10)])
    return global_mean, local


def build(spec,device,with_mobile=True):
    refs = restore(spec,device)
    banks, choice = restore_selected(spec)
    tr = dev_data(spec,"train")
    key = [json_hash(spec),json_hash(tr["ids"]),device]
    path = OUT/("features_"+device.replace(":","")+".pt")
    if not path.exists():
        save(path,training_features(refs.base,tr,device),key)
    deep = load(path,key)
    from advpur.research.diffpure.aspect_discrimination.prototypes import sectors
    from fit import get_records
    records = get_records()
    if [r["sample"] for r in records]!=tr["ids"]:
        raise ValueError("Misaligned features")
    slots = sectors(torch.tensor([r["az"] for r in records],dtype=torch.double),24)
    mean,local = centers(deep,tr["y"],slots)
    # Original training used GPU convolutions in batches of 48. Keep those frozen centers.
    ref = refs.centroids.cpu()
    print("Center check",float((mean-ref).abs().max()),float((unit(mean)*unit(ref)).sum(1).min()))
    if not torch.isfinite(mean).all() or (unit(mean)*unit(ref)).sum(1).min()<.99999:
        raise ValueError("Class center orientation changed")
    net = gr.Response(refs.base,t.TemplateClassifier(banks[choice]),refs.centroids,local).to(device).eval()
    mobile = None
    if with_mobile:
        protocol = read(paths.BASE/"transfer/protocol.json")
        mobile = mobile_classifier(paths.MOBILE,spec,protocol["cache"]["mob8"]["classifier_sha256"])
        mobile = mobile.to(device).eval().requires_grad_(False)
    return net, mobile, refs


def rows_for(ids, route, fields):
    for k,v in fields.items():
        if v.shape!=(len(ids),) or not torch.isfinite(v).all():
            raise ValueError(f"Bad field {k}")
    cpu = {k:v.tolist() for k,v in fields.items()}
    return [dict(sample=sid,route=route,**{k:v[i] for k,v in cpu.items()}) for i,sid in enumerate(ids)]
