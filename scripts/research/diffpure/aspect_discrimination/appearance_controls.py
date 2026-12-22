"""Control for stronger appearance partitions, file order and azimuth-sector phase."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from paths import DOC, OUT, atomic_json, file_hash, init, json_hash, read, source, write_once
from data import dev_data, load, save, since, valid, write_rows
from fit import get_records
from template_bank import SIZE,ROOT,BINS,THRESHOLD,protocol
from advpur.research.diffpure.aspect_discrimination import group_controls as group,templates as t
from advpur.research.diffpure.aspect_discrimination.features import unit
from advpur.research.diffpure.aspect_discrimination.prototypes import sectors
from advpur.research.diffpure.aspect_discrimination.geometry import distance
from advpur.research.diffpure.bias import box

OUTDIR = OUT/"controls"
MODES = ("pixels_kpp","pixels_balanced","pixels_matched","texture_kpp","texture_balanced","order",
         "phase5","phase10","equalangle","half","double")
STARTS = 12


def settings(spec):
    return dict(source=json_hash(protocol(spec)),modes=list(MODES),starts=STARTS,iterations=30,seed=41182,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(group.__file__))})


def train_clusters(records,pixel,texture,mode,label):
    count = BINS if mode not in ("half","double") else BINS//2 if mode=="half" else BINS*2
    n = len(records)
    az = torch.tensor([float(r["az"]) for r in records],dtype=torch.double)
    if mode=="order":
        idx = torch.arange(n)*count//n
    elif mode in ("equalangle","half","double"):
        # Avoid empty sectors even at 7.5 degree resolution, ordering by measured angle.
        idx = torch.empty(n,dtype=torch.long)
        idx[az.argsort(stable=True)] = torch.arange(n)*count//n
    elif mode in ("phase5","phase10"):
        idx = sectors(az-int(mode[5:]),count)
    else:
        source,algorithm = mode.split("_")
        h = {"pixels":pixel,"texture":texture}[source]
        sizes = torch.bincount(sectors(az,count),minlength=count) if algorithm=="matched" else None
        idx = group.partition(h@h.T,count,algorithm,41182+label,STARTS,target=sizes)
    a = F.one_hot(idx,count).float()
    if not a.any(0).all():
        raise ValueError("Empty partition")
    m = unit(a.T @ pixel)
    q = t.quantize(t.shrink(m,THRESHOLD))
    same = idx[:,None]==idx[None,:]
    pairs = torch.triu(same,diagonal=1)
    angles = distance(az[:,None],az[None,:])
    return q,idx,dict(method=mode,label=label,count=count,n=n,total_pairs=int(pairs.sum()),
                      min_size=int(a.sum(0).min()),max_size=int(a.sum(0).max()),
                      near_frac=float((angles[pairs]<=5).double().mean()),mean_angle=float(angles[pairs].mean()),
                      compactness=float((pixel*m[idx]).sum(1).mean()))


def run():
    init("cpu",.1)
    spec = source()
    cfg = settings(spec)
    key = json_hash(cfg)
    write_once(OUTDIR/"protocol.json",cfg)
    tr = dev_data(spec,"train")
    records = get_records()
    if tr["ids"]!=[r["sample"] for r in records] or tr["y"].tolist()!=[r["label"] for r in records]:
        raise ValueError("Training split mismatch")
    pixel = unit(t.centered(tr["raw"],SIZE))
    detail = []
    for v in tr["raw"].split(48):
        band = box(v,5)-box(v,17)
        tile = t.crop(band,96).view(-1,1,96,96)
        both = [unit(F.avg_pool2d((sign*tile).relu(),8).flatten(1)) for sign in (1,-1)]
        detail.append(unit(torch.cat(both,dim=1)))
    texture = torch.cat(detail)
    rows,hashes = [],{}
    start = time.monotonic()
    for mode in MODES:
        path = OUTDIR/(mode+".pt")
        if not valid(path,[key,mode]):
            centers,info = [],[]
            membership = torch.empty_like(tr["y"])
            for label in range(10):
                selected = tr["y"]==label
                records_y = [r for r in records if r["label"]==label]
                q,idx,r = train_clusters(records_y,pixel[selected],texture[selected],mode,label)
                centers.append(q)
                membership[selected] = idx
                info.append(r)
            weights = torch.stack(centers)
            t.check_precision(weights)
            save(path,dict(weights=weights,membership=membership,rows=info),[key,mode])
        hashes[mode] = file_hash(path)
        rows.extend(load(path,[key,mode])["rows"])
        print(mode,since(start),flush=True)
    for name in ("angle","cluster_2901","shuffle_2901"):
        bank = load(ROOT/(name+".pt"),[json_hash(protocol(spec)),name])
        for label in range(10):
            sel = tr["y"]==label
            idx = bank["membership"][sel]
            sizes = torch.bincount(idx)
            az = torch.tensor([r["az"] for r in records if r["label"]==label],dtype=torch.double)
            pairs = torch.triu(idx[:,None]==idx[None,:],diagonal=1)
            ang = distance(az[:,None],az[None,:])[pairs]
            m = unit(F.one_hot(idx,BINS).float().T @ pixel[sel])
            rows.append(dict(method=name,label=label,count=BINS,n=len(idx),total_pairs=int(pairs.sum()),
                             min_size=int(sizes.min()),max_size=int(sizes.max()),
                             near_frac=float((ang<=5).double().mean()),mean_angle=float(ang.mean()),
                             compactness=float((pixel[sel]*m[idx]).sum(1).mean())))
    write_rows(DOC/"appearance_geometry.csv",rows)
    atomic_json(DOC/"appearance_protocol.json",dict(config=cfg,hashes=hashes))
    atomic_json(OUTDIR/"complete.json",dict(protocol=key,seconds=since(start)))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
