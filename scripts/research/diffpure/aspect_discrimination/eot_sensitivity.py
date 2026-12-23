"""Pair the nested 40-chip sample by ID, holding loss or EOT fixed in turn."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from paths import DOC,atomic_json,file_hash,json_hash
from data import write_rows
from verify_archive import unique,read,json_data,check
from summarize_adaptive import matched

GROUPS = ("adaptive_ce_eot2_n100_b20","adaptive_ce_eot4_n40_b20","adaptive_margin_eot4_n100_b20")
KEYS = ("ce2","ce4","margin4")
METHODS = ("ddim","image_near_8101","image_same_8101")


def audit(protocols):
    a,b,c = [p["config"] for p in protocols]
    ids = b["ids"]
    check(len(ids)==len(set(ids))==40 and ids==a["ids"][:40]==c["ids"][:40],"nested EOT subset")
    for p in (a,b,c):
        shared = ("batch","source","repeats","check","search","decision","code")
        check(all(p[k]==a[k] for k in shared),"changed environment")
    check(b["config"]==dict(a["config"],eot=4) and c["config"]==dict(b["config"],loss="margin")
          and a["config"]["loss"]=="ce" and a["config"]["eot"]==2,"different attack protocol")
    for method in METHODS:
        check(len({p["hashes"][method] for p in protocols})==1,method)
    return ids


def main():
    protocols = [json_data(key+"/protocol") for key in GROUPS]
    ids = audit(protocols)
    predictions = [unique(read(key+"/pred"),("method","sample")) for key in GROUPS]
    summary,images,paired = [],[],[]
    for method in METHODS:
        records = []
        for sid in ids:
            rr = [pred[method,sid] for pred in predictions]
            check(all(len({r[k] for r in rr})==1 for k in ("clean","pgd","aa","label")),(method,sid))
            check(all(0<=float(r["linf"])<=8/255+2e-6 for r in rr),sid)
            records.append(dict(method=method,sample=sid,label=rr[0]["label"],
                                **{k:int(v["adaptive"]) for k,v in zip(KEYS,rr)}))
        images.extend(records)
        hits = {k:np.array([r[k]==int(r["label"]) for r in records]) for k in KEYS}
        summary.append(dict(method=method,n=len(ids),**{k:int(v.sum()) for k,v in hits.items()},
                            joint=int(np.logical_and.reduce(list(hits.values())).sum())))
        for a,b in (("ce4","ce2"),("margin4","ce4"),("margin4","ce2")):
            paired.append(dict(method=method,condition=a,ref=b,**matched(hits[a],hits[b])))
        print(summary[-1])
    for name,rows in (("summary",summary),("pred",images),("paired",paired)):
        write_rows(DOC/("eot_sensitivity_"+name+".csv"),rows)
    atomic_json(DOC/"eot_sensitivity_protocol.json",dict(ids=ids,code=file_hash(Path(__file__)),
        sources={k:json_hash(p) for k,p in zip(GROUPS,protocols)}))


if __name__=="__main__":
    main()
