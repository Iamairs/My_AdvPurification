"""Fit clean-train prototype banks. Never read val/test images to construct a bank."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import torch

from paths import DOC, OUT, atomic_json, classifier, file_hash, init, json_hash, read, source, split, write_once
from data import gpu_memory, load, save, since, valid, write_rows
from fit import get_records
from advpur.research.diffpure.aspect_discrimination import prototypes as proto

ROOT = OUT/"prototype"
SEEDS = tuple(range(2901,2906))
LAYERS = ("l3s","l3","l4")
TEMP = .005


def recipes():
    banks = {}
    for layer in LAYERS:
        for method in ("mean","gallery"):
            banks[f"{layer}_{method}"] = dict(layer=layer,kind=method,bins=1,seed=0)
        for bins in ((24,12) if layer=="l3s" else (24,)):
            banks[f"{layer}_angle{bins}"] = dict(layer=layer,kind="angle",bins=bins,seed=0)
            for kind in ("shuffle","cluster"):
                for seed in SEEDS:
                    banks[f"{layer}_{kind}{bins}_{seed}"] = dict(layer=layer,kind=kind,bins=bins,seed=seed)
    return banks


def protocol(spec):
    return dict(source=json_hash(spec), train=spec["splits"]["train"],
                angles=read(OUT/"catalog.json")["ids_hash"], temperature=TEMP,
                recipes=recipes(), classifier=spec["classifier"]["sha256"],
                code={p.name:file_hash(p) for p in (Path(__file__),Path(proto.__file__))})


def restore(name,spec,base,device):
    _,pooling,bank = name.split("_",2)
    recipe = recipes()[bank]
    if pooling not in ("soft","max"):
        raise ValueError(name)
    key = json_hash(protocol(spec))
    path = ROOT/(bank+".pt")
    payload = load(path,[key,bank])
    net = proto.PrototypeClassifier(base,recipe["layer"],payload["centers"],payload["counts"],TEMP,pooling)
    digest = json_hash([key,bank,file_hash(path),pooling])
    return net.eval().requires_grad_(False).to(device),None,digest


@torch.no_grad()
def run(device):
    init(device,.12)
    start = time.monotonic()
    spec = source()
    cfg = protocol(spec)
    write_once(ROOT/"protocol.json",cfg)
    key = json_hash(cfg)
    records = get_records()
    train = split(spec,"train")
    raw,y,ids = zip(*(train[i] for i in range(len(train))))
    if list(ids)!=[r["sample"] for r in records] or list(y)!=[r["label"] for r in records]:
        raise ValueError("Train ID or class mismatch")
    base = classifier(spec,device)
    teacher = {}
    rows,hashes = [],{}
    for bank,r in cfg["recipes"].items():
        path = ROOT/(bank+".pt")
        tag = [key,bank]
        layer = r["layer"]
        if not valid(path,tag):
            if layer not in teacher:
                feats = [proto.representation(base,x.to(device),layer).cpu() for x in torch.stack(raw).split(64)]
                teacher[layer] = torch.cat(feats)
            centers,counts,membership = proto.build_bank(teacher[layer],records,r["kind"],r["bins"],r["seed"])
            save(path,dict(centers=centers,counts=counts,membership=membership),tag)
        item = load(path,tag)
        counts = item["counts"]
        size = counts[counts>0]
        if counts.sum()!=len(records) or len(item["membership"])!=len(records):
            raise ValueError("Unexpected bank population")
        if r["kind"]=="shuffle":
            ref = f"{layer}_angle{r['bins']}"
            other = load(ROOT/(ref+".pt"),[key,ref])
            if not torch.equal(other["counts"],counts):
                raise ValueError("Shuffle changed sector sizes")
        hashes[bank] = file_hash(path)
        rows.append(dict(bank=bank,**r,n=int(size.sum()),prototypes=len(size),min=int(size.min()),
                         max=int(size.max()),membership=json_hash(item["membership"].tolist())))
        print(bank,len(size),int(size.min()),int(size.max()),since(start),flush=True)
    write_rows(DOC/"prototype_banks.csv",rows)
    atomic_json(DOC/"prototype_protocol.json",dict(config=cfg,hashes=hashes))
    atomic_json(ROOT/"complete.json",dict(protocol=key,seconds=since(start),peak=gpu_memory(device)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
