"""Disable diffusion at inference on the very same direct and selected inputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from paths import DOC,atomic_json,classifier,file_hash,init,json_hash,source
from data import write_rows
from compare_templates import load_bank
from replay_candidates import POST,get_sources,fingerprint
from summarize_adaptive import matched
from paired_whitebox import REPLAYS,DIRECT
from verify_archive import read,json_data,unique
from advpur.research.diffpure.aspect_discrimination.templates import TemplateClassifier

METHODS = ("fusion_angle",*POST)


def compose(pool,selected):
    if not pool or len(selected)!=len(next(iter(pool.values()))) or any(k not in pool for k in selected):
        raise ValueError("Missing candidate")
    return torch.stack([pool[k][i] for i,k in enumerate(selected)])


def decompose(with_ddim,static,verified):
    """Explain the gap to the static guarantee on these exact selected inputs."""
    a,b,r = (np.asarray(x,bool) for x in (with_ddim,static,verified))
    if a.ndim!=1 or not len(a) or a.shape!=b.shape or a.shape!=r.shape or (r & ~b).any():
        raise ValueError("Selected input violates the static verdict")
    lost = int((r & ~a).sum())
    retained = int((~r & b & a).sum())
    saved = int((~b & a).sum())
    if int(a.sum())-int(r.sum())!=retained+saved-lost:
        raise ValueError("Inconsistent comparison to verified static predictions")
    return dict(verified=int(r.sum()),lost_verified=lost,both_correct_unverified=retained,
                lost_unverified=int((~r & b & ~a).sum()),**matched(a,b))


@torch.no_grad()
def run():
    init("cpu",.1)
    spec = source()
    base = classifier(spec,"cpu")
    table = []
    verdicts = unique((r for r in read("appearance_status") if r["stage"]=="test"),("sample",))
    config = dict(source=json_hash(spec),code=file_hash(Path(__file__)),cohorts=[])
    for i,(key,direct) in enumerate(zip(REPLAYS,DIRECT)):
        replay = unique(read(key+"/pred"),("method","sample"))
        predictions = unique(read(direct+"/pred"),("method","sample"))
        meta = json_data(key+"/protocol")
        d,ids,make,_,_ = get_sources(i==1,spec,base)
        y = d["y"]
        if ids!=meta["config"]["ids"]:
            raise ValueError("Cohort not reproduced")
        config["cohorts"].append(dict(replay=json_hash(meta),direct=json_hash(json_data(direct+"/protocol"))))
        for method in METHODS:
            bank = method.split("_",1)[1]
            raw = TemplateClassifier(load_bank(spec,bank))
            pool = make(method)
            if i==0:
                del pool["own_ce"]
            if {k:fingerprint(x) for k,x in pool.items()}!=meta["methods"][method]["inputs"]:
                raise ValueError("Unmatched inputs")
            selected = [replay[method,s]["selected"] for s in ids]
            screen = compose(pool,selected)
            for route,x,preds in (("direct",pool["own_margin"],predictions),("fresh",screen,replay)):
                v = torch.tensor([int(preds[method,s]["adaptive" if route=="direct" else "fresh_10"]) for s in ids])
                if y.tolist()!=[int(preds[method,s]["label"]) for s in ids]:
                    raise ValueError("Class labels changed")
                u = raw(x).argmax(1)
                linf = (x-d["raw"]).abs().flatten(1).amax(1)
                if (not torch.isfinite(x).all() or x.min()<0 or x.max()>1 or linf.max()>8/255+2e-6):
                    raise ValueError("Different display budget")
                for j,s in enumerate(ids):
                    verdict = verdicts[(s,)]
                    if verdict[bank] not in ("R","E","C") or int(verdict["label"])!=int(y[j]):
                        raise ValueError("Missing static verdict")
                    table.append(dict(cohort=("primary","confirm")[i],method=method,route=route,
                                      sample=s,label=int(y[j]),candidate="own_margin" if route=="direct" else selected[j],
                                      static=int(u[j]),with_ddim=int(v[j]),linf=float(linf[j]),
                                      verified=int(verdict[bank]=="R")))
    summary = []
    for name in METHODS:
        for route in ("direct","fresh"):
            for group in ("primary","confirm","pooled"):
                q = [r for r in table if r["method"]==name and r["route"]==route and
                     (r["cohort"]==group or group=="pooled")]
                if len({r["sample"] for r in q})!=len(q) or len(q)!=(200 if group=="pooled" else 100):
                    raise ValueError("Incorrect ablation pairing")
                a,b = (np.array([r[k]==r["label"] for r in q]) for k in ("with_ddim","static"))
                summary.append(dict(cohort=group,method=name,route=route,with_ddim=int(a.sum()),static=int(b.sum()),
                                    **decompose(a,b,[r["verified"] for r in q])))
                if group=="pooled":
                    print(summary[-1])
    write_rows(DOC/"static_ablation.csv",summary)
    write_rows(DOC/"static_ablation_images.csv",table)
    atomic_json(DOC/"static_ablation_protocol.json",config)


if __name__=="__main__":
    run()
