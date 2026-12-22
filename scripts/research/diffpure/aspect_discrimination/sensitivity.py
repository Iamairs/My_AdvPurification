"""How much does replacing the training positive actually rotate a local image update?"""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from paths import DOC, OUT, atomic_json, classifier, file_hash, init, json_hash, source
from data import dev_data, gpu_memory, since, write_rows
from extra import spatial_encoder
from fit import get_records, sample_pairs
from report import csv_rows
from advpur.research.diffpure.aspect_discrimination.features import unit
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors


def field_stats(field,ce,query,anchors,ids,choices,margin):
    """Take per-chip gradients w.r.t. a zero 32x32 residual in the adapter's output basis."""
    def grad(v):
        return torch.autograd.grad(v.sum(),field,retain_graph=True)[0].flatten(1)
    def cosine(g,h):
        return F.cosine_similarity(g,h,dim=1,eps=1e-12)
    def scale(g):
        return g.norm(dim=1).clamp_min(1e-12)
    v = unit(query)
    def distance(j):
        return 1-(v*unit(anchors[j])).sum(1)
    active = choices["valid"][ids]
    if not active.all():
        raise ValueError("Missing paired samples")
    own = distance(ids)
    negative = distance(choices["aligned"][0,ids])
    a = distance(choices["near"][0,ids])
    b = distance(choices["same"][0,ids])
    hinge_a,hinge_b = a-negative+margin,b-negative+margin
    g_a,g_b = grad(a),grad(b)
    g_ce = grad(ce)
    full_a = g_ce+2*(grad(own)+g_a+grad(F.relu(hinge_a)))
    full_b = g_ce+2*(grad(own)+g_b+grad(F.relu(hinge_b)))
    denom = .5*(scale(full_a)+scale(full_b))
    return dict(hinge_near=hinge_a>0,hinge_same=hinge_b>0,
                near_pos_dist=a.detach(),same_pos_dist=b.detach(),
                cos_positive=cosine(g_a,g_b),cos_full=cosine(full_a,full_b),
                cos_ce_near=cosine(g_ce,full_a),cos_ce_same=cosine(g_ce,full_b),
                same_sign=(full_a.sign()==full_b.sign()).float().mean(1),
                relative_change=(full_a-full_b).norm(dim=1)/denom,
                grad_near=full_a.norm(dim=1),grad_same=full_b.norm(dim=1),
                ce_norm=g_ce.norm(dim=1),nonzero=(full_a.norm(dim=1)>0)&(full_b.norm(dim=1)>0))


def run(device):
    init(device,.095)
    start = time.monotonic()
    spec = source()
    train = dev_data(spec,"train")
    records = get_records()
    if train["ids"]!=[r["sample"] for r in records] or train["y"].tolist()!=[r["label"] for r in records]:
        raise ValueError("Invalid catalog")
    net = classifier(spec,device)
    with torch.no_grad():
        parts = [spatial_encoder(net,x.to(device)) for x in train["raw"].split(64)]
        anchors = [torch.cat([p[i] for p in parts]) for i in range(2)]
    choices,hashes = sample_pairs(records,neighbors(records),anchors[0],8101,device)
    if [r["sha256"] for r in hashes]!=[r["sha256"] for r in csv_rows(OUT/"pairing_8101.csv")]:
        raise ValueError("Wrong sampling")
    rows = []
    for route in ("clean","current","old"):
        stored = [[],[]]
        for ids in torch.arange(len(records)).split(32):
            x = train[route][ids].to(device)
            y = train["y"][ids].to(device)
            f = torch.zeros(len(x),1,32,32,device=device,requires_grad=True)
            z = (x+(8/255)*F.interpolate(f,size=x.shape[-2:],mode="bilinear",align_corners=False)).clamp(0,1)
            h,space,logits = spatial_encoder(net,z)
            ce = F.cross_entropy(logits,y,reduction="none")
            for i,(v,m) in enumerate(((h,.2),(space,.05))):
                stats = field_stats(f,ce,v,anchors[i],ids.to(device),choices,m)
                stored[i].append(dict(correct=logits.argmax(1)==y,**stats))
        for layer,parts in zip(("l4","l3s"),stored):
            data = {k:torch.cat([v[k] for v in parts]).detach().double().cpu() for k in parts[0]}
            if not all(torch.isfinite(v).all() for v in data.values()):
                raise ValueError("Invalid local gradient")
            hit = data.pop("correct").bool()
            for subset,mask in (("all",torch.ones_like(hit)),("correct",hit),("wrong",~hit)):
                if not mask.any():
                    continue
                row = dict(route=route,layer=layer,subset=subset,n=int(mask.sum()),
                           **{k:round(float(v[mask].mean()),7) for k,v in data.items()},
                           median_cos=round(float(data["cos_full"][mask].median()),7),
                           median_change=round(float(data["relative_change"][mask].median()),7))
                rows.append(row)
                print(route,layer,subset,row["n"],row["cos_positive"],row["cos_full"],row["same_sign"],
                      row["relative_change"],since(start),flush=True)
    write_rows(DOC/"sensitivity.csv",rows)
    atomic_json(DOC/"sensitivity_protocol.json",dict(code=file_hash(Path(__file__)),source=json_hash(spec),
                seed=8101,pair_epoch=1,n=len(records),level="zero bounded residual before bilinear interpolation",
                seconds=since(start),peak=gpu_memory(device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
