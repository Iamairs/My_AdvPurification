"""Bounds that do not assume anything about the DDIM auxiliary probability vector."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source
from data import load,save,valid,write_rows
from fixed import scenarios
from compare_templates import load_bank
from template_bank import SIZE,AMPLITUDE
from template_scores import partitions
from advpur.research.diffpure.aspect_discrimination import box_verify as box,templates as t,fusion_bounds as fb

DEST = OUT/"fusion_envelope"


def protocol(spec):
    if AMPLITUDE!=fb.AMPLITUDE:
        raise ValueError("Bound not configured for these probabilities")
    return dict(source=json_hash(spec),bank=read(DOC/"template_protocol.json")["hashes"]["angle"],
                epsilon=8,amplitude=AMPLITUDE,guard=fb.THRESHOLD,mix=box.MIX,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(fb.__file__),Path(box.__file__))})


def build(data,w):
    x = t.to_pixels(data["raw"],SIZE).numpy()
    y = data["y"].numpy()
    weights = w.long().numpy()
    scores,dist = box.integer_scores(x,weights)
    rows = [None]*len(x)
    points = x*box.MIX
    for k in np.unique(y):
        ix = np.flatnonzero(y==k)
        lower,indices = box.pair_rows(scores[ix],dist,int(k),w.shape[1],8)
        rivals = weights.reshape(-1,len(x[0]))[indices]
        for j,i in enumerate(ix):
            down,d,_ = fb.compare(x[i],weights[k],rivals,lower[j],-1)
            up,p,_ = fb.compare(x[i],weights[k],rivals,lower[j],1)
            cert = int(down=="robust")
            fail = int(up=="error")
            if cert and fail:
                raise ValueError("Contradictory bounds")
            if p is not None:
                points[i] = p
            elif d is not None:
                points[i] = d
            value = (weights.reshape(-1,x.shape[1]) @ points[i]).reshape(len(w),-1).max(1)
            gap = (value[k]-np.delete(value,k).max())/(box.MIX*t.SCALE*255)
            if fail and gap>=-AMPLITUDE or cert and gap<=AMPLITUDE:
                raise ValueError("Incorrect template gap")
            if not np.isfinite(gap):
                raise ValueError("Nonfinite score gap")
            rows[i] = dict(sample=data["ids"][i],label=int(k),protected=cert,forced_error=fail,
                           shifted_down=down,shifted_up=up,candidate_gap=float(gap),
                           sha256=hashlib.sha256(points[i].astype("<i4").tobytes()).hexdigest())
    return dict(rows=rows,points=torch.from_numpy(points.astype(np.int32)))


def candidate(raw,points):
    v = raw.clone()
    start = (v.shape[-1]-SIZE)//2
    v[:,:,start:start+SIZE,start:start+SIZE] = points.float().view(-1,1,SIZE,SIZE)/(255*box.MIX)
    if v.min()<0 or v.max()>1 or (v-raw).abs().max()>8/255+2e-6:
        raise ValueError("Template candidate outside box")
    return v


def run():
    init("cpu",.1)
    spec = source()
    cfg = protocol(spec)
    w = load_bank(spec,"angle")
    t.check_precision(w)
    summary,images = [],[]
    for stage in ("test","vv"):
        data = scenarios(spec,stage)
        tag = [json_hash(cfg),stage,json_hash(data["ids"])]
        path = DEST/f"{stage}.pt"
        if not valid(path,tag):
            save(path,build(data,w),tag)
        pack = load(path,tag)
        rr = pack["rows"]
        if [r["sample"] for r in rr]!=data["ids"] or [r["label"] for r in rr]!=data["y"].tolist():
            raise ValueError("Input alignment changed")
        v = candidate(data["raw"],pack["points"])
        score = t.TemplateClassifier(w)(v)
        y = data["y"]
        gap = score.gather(1,y[:,None]).flatten()-score.scatter(1,y[:,None],-torch.inf).amax(1)
        protect = np.array([r["protected"] for r in rr],bool)
        fail = np.array([r["forced_error"] for r in rr],bool)
        if (gap.numpy()[fail]>=-AMPLITUDE).any() or (gap.numpy()[protect]<=AMPLITUDE).any():
            raise ValueError("Float32 witness replay failed")
        for name,m in partitions(stage,data["ids"],y,spec):
            n = int(m.sum())
            a,b = int(protect[m].sum()),int(fail[m].sum())
            summary.append(dict(stage=stage,subset=name,n=n,protected=a,forced_error=b,unknown=n-a-b,
                                lower=round(100*a/n,4),upper=round(100*(n-b)/n,4)))
            if name in ("all","held"):
                print(summary[-1],flush=True)
        images.extend(dict(stage=stage,**r) for r in rr)
    write_rows(DOC/"fusion_interval.csv",summary)
    write_rows(DOC/"fusion_cases.csv",images)
    atomic_json(DOC/"fusion_protocol.json",cfg)


if __name__=="__main__":
    run()
