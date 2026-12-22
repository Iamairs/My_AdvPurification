"""Stress the pre-registered centered template bank with integer translations, without padding."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC, atomic_json, file_hash, init, json_hash, source
from data import since,write_rows
from compare_templates import load_bank,cases
from template_bank import SIZE,protocol
from advpur.research.diffpure.aspect_discrimination import templates as t

STAGES = ("val","test","vv","dep30","cv")
METHODS = ("angle","pixels_balanced","texture_balanced")
RADII = (0,1,2,4)


def offsets(r):
    if r==0:
        return [(0,0)]
    return [(u,v) for u in (-r,0,r) for v in (-r,0,r) if u or v]


def shifted(x,dy,dx):
    k = (x.shape[-1]-SIZE)//2
    if (abs(dx)>k or abs(dy)>k or x.shape[-1]!=x.shape[-2]):
        raise ValueError("Cannot translate without filling unknown pixels")
    return x[:,:,k+dy:k+dy+SIZE,k+dx:k+dx+SIZE]


def evaluate(data,w):
    y = data["y"]
    flat = w.flatten(0,1).double()
    labels = torch.arange(len(w)).repeat_interleave(w.shape[1])
    penalty = 8*torch.cdist(flat,flat,p=1).long()
    results = {}
    for radius in RADII:
        for dy,dx in offsets(radius):
            raw = t.to_pixels(shifted(data["raw"],dy,dx),SIZE)
            # Same exact integer arithmetic as the single-witness conservative bound.
            scores = (raw.double() @ flat.T).long()
            hit = labels[scores.argmax(1)]==y
            idx = scores.masked_fill(labels[None]!=y[:,None],-10**14).argmax(1)
            gap = scores.gather(1,idx[:,None])-scores-penalty[idx]
            lower = gap.masked_fill(labels[None]==y[:,None],10**14).amin(1)
            bound = t.certified(lower)
            if (bound & ~hit).any():
                raise ValueError("Inconsistent single witness")
            results[dy,dx] = (hit.numpy(),bound.numpy())
    return results


def run():
    init("cpu",.1)
    start = time.monotonic()
    spec = source()
    summary,details = [],[]
    for stage in STAGES:
        data,groups = cases(spec,stage)
        for method in METHODS:
            w = load_bank(spec,method)
            t.check_precision(w)
            results = evaluate(data,w)
            directions = []
            for r in RADII:
                current = offsets(r)
                directions.extend(current)
                clean,cert = [np.stack([results[o][k] for o in current]) for k in (0,1)]
                cum_hit,cum_cert = [np.logical_and.reduce([results[o][k] for o in directions]) for k in (0,1)]
                for subset,m in groups:
                    summary.append(dict(stage=stage,method=method,subset=subset,r=r,n=int(m.sum()),
                                        settings=len(directions),mean_clean=round(float(clean[:,m].mean()*100),4),
                                        mean_cert=round(float(cert[:,m].mean()*100),4),
                                        all_clean=round(float(cum_hit[m].mean()*100),4),
                                        all_cert=round(float(cum_cert[m].mean()*100),4)))
                for dy,dx in current:
                    h,c = results[dy,dx]
                    details.append(dict(stage=stage,method=method,dy=dy,dx=dx,n=len(h),clean=int(h.sum()),
                                        conservative=int(c.sum())))
            print(stage,method,since(start),flush=True)
    write_rows(DOC/"translation.csv",summary)
    write_rows(DOC/"translation_detail.csv",details)
    atomic_json(DOC/"translation_protocol.json",dict(code=file_hash(Path(__file__)),cfg=json_hash(protocol(spec)),
                radii=list(RADII),offsets={str(r):offsets(r) for r in RADII},seconds=since(start)))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
