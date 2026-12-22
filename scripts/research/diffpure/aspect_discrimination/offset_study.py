"""Fixed 3x3 and 5x5 spatial search to diagnose translation sensitivity without angle metadata."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source
from data import load,save,since,valid,write_rows
from compare_templates import cases,load_bank,STAGES
from advpur.research.diffpure.aspect_discrimination import offsets as o,templates as t

METHODS = ("angle","pixels_balanced","texture_balanced","pixels_kpp")
RADIUS = 2
QUERY = 1
OUTDIR = OUT/"offsets"


def evaluate(pack,w,distances,radius):
    x,y = pack["raw"],pack["y"]
    net = o.WindowClassifier(w,radius)
    coords = o.lattice(QUERY)
    hits,margins = [],[]
    for i in range(0,len(y),128):
        chip = x[i:i+128]
        pixels = (chip.double()*255).round().long()
        if not torch.equal(pixels.float()/255,chip):
            raise ValueError("8-bit conversion mismatch")
        label = y[i:i+128]
        hit,lower = o.evaluate_lattice(pixels,label,w,radius,QUERY,distances)
        if (t.certified(lower)&~hit).any():
            raise ValueError("Certificate for a misplaced hit")
        if i==0:
            for j,(dy,dx) in enumerate(coords):
                translated = torch.roll(chip,(-dy,-dx),(-2,-1))
                pred = net(translated).argmax(1)
                if not torch.equal(hit[:,j],pred==label):
                    raise ValueError("Incorrect translation")
        hits.append(hit)
        margins.append(lower)
    return dict(hit=torch.cat(hits),margin=torch.cat(margins))


def run():
    init("cpu",.1)
    torch.set_num_threads(5)
    spec = source()
    meta = dict(source=json_hash(spec),methods=list(METHODS),radii=[0,1,2],query=QUERY,
                controls=read(DOC/"appearance_protocol.json")["hashes"],
                base=read(DOC/"template_protocol.json")["hashes"],guard=t.GUARD,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(o.__file__))})
    start = time.monotonic()
    rows = []
    saved = {}
    for stage in STAGES:
        data,groups = cases(spec,stage)
        saved[stage] = ({k:data[k] for k in ("ids","raw","y")},groups)
        del data
    for method in METHODS:
        w = load_bank(spec,method)
        distances = o.integer_distances(w,RADIUS)
        for stage,(pack,groups) in saved.items():
            for radius in meta["radii"]:
                path = OUTDIR/stage/f"{method}_{radius}.pt"
                identity = [json_hash(meta),method,radius,json_hash(pack["ids"])]
                if not valid(path,identity):
                    save(path,evaluate(pack,w,distances,radius),identity)
                d = load(path,identity)
                clean,cert = d["hit"].numpy(),t.certified(d["margin"]).numpy()
                center = o.lattice(QUERY).index((0,0))
                for sub,m in groups:
                    v = dict(clean=clean[m,center],cert=cert[m,center],all_clean=clean[m].all(1),
                             all_cert=cert[m].all(1))
                    rows.append(dict(stage=stage,method=method,radius=radius,subset=sub,n=int(m.sum()),
                                     **{k:round(100*float(z.mean()),4) for k,z in v.items()}))
                print(method,stage,radius,round(float(clean.all(1).mean()*100),2),
                      round(float(cert.all(1).mean()*100),2),since(start),flush=True)
    write_rows(DOC/"offsets.csv",rows)
    atomic_json(DOC/"offsets_protocol.json",meta)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
