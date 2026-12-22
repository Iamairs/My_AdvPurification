"""Resolve tiny residual margins using exact dyadic and 8-bit input arithmetic."""
from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import torch

from paths import DOC, atomic_json, file_hash, init, json_hash, read, source
from data import load, write_rows
from fixed import scenarios
from report import csv_rows,contrast
from template_scores import partitions
from template_bank import SIZE, ROOT, protocol
from advpur.research.diffpure.aspect_discrimination import templates as t


def min_gap(w,label,lower,upper):
    """Return the minimum over rivals of their best single linear witness, in exact units."""
    others = w[np.arange(len(w))!=label].reshape(-1,w.shape[-1])
    own = w[label]
    # Bound intermediate sums to rule out overflow before forming the products.
    maximum = int(np.abs(w).sum(-1).max())*2*int(upper.max())
    if maximum>=2**63 or (lower<0).any() or (upper<lower).any():
        raise ValueError("Unsafe exact sum")
    result = []
    for other in others:
        diff = own-other
        score = np.minimum(diff*lower,diff*upper).sum(1)
        result.append(int(score.max()))
    return min(result)


def verify_open(pixels,w,label):
    # For PNG inputs in [0,1], every nonzero float32 value is at least 1/255,
    # hence multiplying the stored center by 2**32 produces exact integers.
    gray = np.rint(pixels.astype(np.float64)*255).astype(np.int64)
    exact = min_gap(w,label,np.maximum(gray-8,0),np.minimum(gray+8,255))
    mul = 2**32
    center = pixels.astype(np.float64)*mul
    if not np.array_equal(center,np.rint(center)):
        raise ValueError("Unexpected dyadic center")
    q = center.astype(np.int64)*255
    shifted = min_gap(w,label,np.maximum(q-8*mul,0),np.minimum(q+8*mul,255*mul))
    # Both statements concern real-valued perturbations and float64 scores.
    # Add one extra rounding unit for the final subtraction in the score gap.
    d = w.shape[-1]
    error = float(2*np.abs(w).sum(-1).max()/t.SCALE)*(d+1)*2**-52/(1-(d+1)*2**-52)
    a,b = exact/(255*t.SCALE),shifted/(255*mul*t.SCALE)
    return dict(ticks=exact,dyadic_ticks=shifted,dyadic_scale=mul,margin_png=a,margin_float_center=b,
                score_error=error,both_strict=bool(min(a,b)>error))


def run():
    init("cpu",.1)
    spec = source()
    source_rows = csv_rows(DOC/"box_images.csv")
    cases = [r for r in source_rows if r["status"]=="open"]
    rows = []
    for stage in sorted({r["stage"] for r in cases}):
        data = scenarios(spec,stage)
        for r in cases:
            if r["stage"]!=stage:
                continue
            name = r["bank"]
            chip = data["ids"].index(r["sample"])
            y = int(data["y"][chip])
            if y!=int(r["label"]):
                raise ValueError("Incorrect label")
            x = t.crop(data["raw"][chip:chip+1],SIZE)[0].numpy()
            w = load(ROOT/(name+".pt"),[json_hash(protocol(spec)),name])["weights"].long().numpy()
            row = dict(sample=r["sample"],stage=stage,bank=name,label=y,**verify_open(x,w,y))
            rows.append(row)
            print(row)
    if rows:
        write_rows(DOC/"box_boundary.csv",rows)
    completed = {(r["stage"],r["bank"],r["sample"]) for r in rows if r["both_strict"]}
    final,paired = [],[]
    for stage in ("test","vv"):
        data = scenarios(spec,stage)
        groups = partitions(stage,data["ids"],data["y"],spec)
        results = {}
        for name in protocol(spec)["banks"]:
            rr = [r for r in source_rows if r["stage"]==stage and r["bank"]==name]
            if [r["sample"] for r in rr]!=data["ids"]:
                raise ValueError("Incomplete proof records")
            status = np.array(["robust" if (stage,name,r["sample"]) in completed else r["status"] for r in rr])
            if not np.isin(status,["clean_error","robust","error","open"]).all():
                raise ValueError("Unexpected proof outcome")
            results[name] = status=="robust"
            for subset,m in groups:
                count = {k:int((status[m]==k).sum()) for k in ("clean_error","robust","error","open")}
                n = int(m.sum())
                if sum(count.values())!=n:
                    raise ValueError("Chip totals disagree")
                final.append(dict(stage=stage,bank=name,subset=subset,n=n,**count,
                                  lower=round(100*count["robust"]/n,5),
                                  upper=round(100*(count["robust"]+count["open"])/n,5)))
        for mode in ("mean","unshrunk","cluster","shuffle"):
            ref = np.stack([v for n,v in results.items() if n.split("_")[0]==mode])
            for subset,m in groups:
                paired.append(dict(stage=stage,method="angle",ref=mode,subset=subset,
                                   **contrast(results["angle"][m],ref[:,m])))
    write_rows(DOC/"box_final.csv",final)
    write_rows(DOC/"box_final_paired.csv",paired)
    atomic_json(DOC/"box_boundary_protocol.json",dict(code=file_hash(Path(__file__)),
                proof=file_hash(DOC/"box_images.csv"),cases=len(cases),
                closed=sum(q["both_strict"] for q in rows)))


if __name__=="__main__":
    run()
