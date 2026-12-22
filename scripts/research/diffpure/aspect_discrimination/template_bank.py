"""Reproduce the clean validation selection and build train-only integer pixel banks."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import torch

from paths import DOC, OUT, atomic_json, file_hash, init, json_hash, read, source, write_once
from data import dev_data, load, save, since, write_rows
from fit import get_records
from advpur.research.diffpure.aspect_discrimination import templates as t,prototypes as p

ROOT = OUT/"templates"
SIZE = 48
THRESHOLD = .3
BINS = 24
AMPLITUDE = .1
SEEDS = tuple(range(2901,2906))
PRIMARY = ("angle","cluster_2901","shuffle_2901","mean","unshrunk")


def configs():
    cfg = dict(angle=("angle",0,THRESHOLD),mean=("mean",0,THRESHOLD),unshrunk=("angle",0,0.))
    for k in ("cluster","shuffle"):
        for s in SEEDS:
            cfg[f"{k}_{s}"] = (k,s,THRESHOLD)
    return {k:dict(kind=v[0],seed=v[1],threshold=v[2],size=SIZE,bins=BINS) for k,v in cfg.items()}


def protocol(spec):
    return dict(source=json_hash(spec),train=read(OUT/"cache/train/complete.json")["protocol"],
                angles=read(OUT/"catalog.json")["ids_hash"],scale=t.SCALE,guard=t.GUARD,
                bins=BINS,size=SIZE,threshold=THRESHOLD,amplitude=AMPLITUDE,banks=configs(),
                code={q.name:file_hash(q) for q in (Path(__file__),Path(t.__file__),Path(p.__file__))})


def restore(bank,spec,device):
    key = json_hash(protocol(spec))
    if bank not in configs():
        raise ValueError(bank)
    path = ROOT/(bank+".pt")
    payload = load(path,[key,bank])
    net = t.TemplateClassifier(payload["weights"]).to(device).eval()
    return net,json_hash([key,bank,file_hash(path)])


def select(train,val,records):
    rows = []
    for size in (96,64,48):
        test = t.centered(val["raw"],size)
        h,counts,_ = p.build_bank(t.centered(train["raw"],size),records,"angle",BINS)
        y = val["y"]
        labels = torch.arange(len(counts)).repeat_interleave(BINS)
        for threshold in (0.,.3,.6,1.,1.5,2.,3.):
            w = t.shrink(h.flatten(0,1),threshold)
            if (w.norm(dim=1)<.9).any():
                continue
            s = test @ w.T
            winner = s.argmax(1)
            correct = labels[winner]==y
            dist = torch.cdist(w.double(),w.double(),p=1).float()
            lower = s.gather(1,winner[:,None])-s-(8/255)*dist[winner]
            margin = lower.masked_fill(labels[None]==y[:,None],torch.inf).amin(1)
            rows.append(dict(size=size,threshold=threshold,n=len(y),clean=int(correct.sum()),
                             single=int((correct & (margin>0)).sum()),median=float(margin.median())))
    best = max(rows,key=lambda r:(r["single"],r["clean"]))
    if (best["size"],best["threshold"])!=(SIZE,THRESHOLD):
        raise ValueError("Development selection not reproduced")
    print("selected",best,flush=True)
    write_rows(DOC/"template_selection.csv",rows)


def run():
    init("cpu",.1)
    clock = time.monotonic()
    spec = source()
    cfg = protocol(spec)
    key = json_hash(cfg)
    write_once(ROOT/"protocol.json",cfg)
    records = get_records()
    train,val = [dev_data(spec,k) for k in ("train","val")]
    if (train["ids"]!=[r["sample"] for r in records] or train["y"].tolist()!=[r["label"] for r in records]
            or set(train["ids"]).intersection(val["ids"])):
        raise ValueError("Bad train population")
    select(train,val,records)
    hashes,rows = {},[]
    for name,opts in cfg["banks"].items():
        path = ROOT/(name+".pt")
        bank = t.make_weights(train["raw"],records,**opts)
        t.check_precision(bank["weights"])
        if name=="angle":
            original = bank["counts"]
        if opts["kind"]=="shuffle" and not torch.equal(bank["counts"],original):
            raise ValueError("Shuffle changed sizes")
        # Preserve validated weights across replay, and compare actual rebuilt tensors.
        if path.exists() and path.with_suffix(".json").exists():
            previous = load(path,[key,name])
            if not all(torch.equal(previous[k],v) for k,v in bank.items()):
                raise ValueError("Different rebuilt bank")
        else:
            save(path,bank,[key,name])
        hashes[name] = file_hash(path)
        rows.append(dict(bank=name,**opts,templates=bank["counts"].numel(),min=int(bank["counts"].min()),
                         max=int(bank["counts"].max()),l1_max=float(bank["weights"].abs().sum(-1).max())/t.SCALE,
                         ids_hash=json_hash(bank["membership"].tolist())))
        print(name,rows[-1]["l1_max"],since(clock),flush=True)
    write_rows(DOC/"template_banks.csv",rows)
    atomic_json(DOC/"template_protocol.json",dict(config=cfg,hashes=hashes))
    atomic_json(ROOT/"complete.json",dict(protocol=key,seconds=since(clock)))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
