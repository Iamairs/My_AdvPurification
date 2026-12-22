"""Compare training partitions on untouched data and additional views at 8/255."""
from __future__ import annotations
import argparse
from collections import Counter
import math
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source
from data import load,save,since,valid,write_rows
from fixed import scenarios
from report import contrast,csv_rows
from appearance_controls import OUTDIR,MODES,settings
from external_views import get_extra
from template_bank import ROOT,SIZE,protocol
from template_scores import partitions
from template_verify import verify,check_data
from boundary_audit import verify_open
from advpur.research.diffpure.aspect_discrimination import templates as t,box_verify as box

BASES = ("angle","cluster_2901","shuffle_2901","mean","unshrunk")
STAGES = ("val","test","vv","dep30","cv")
DEST = OUT/"comparison"


def load_bank(spec,name):
    if name in MODES:
        folder,meta,cfg = OUTDIR,"appearance_protocol",settings(spec)
    else:
        folder,meta,cfg = ROOT,"template_protocol",protocol(spec)
    registered = read(DOC/(meta+".json"))
    path = folder/(name+".pt")
    if cfg!=registered["config"] or file_hash(path)!=registered["hashes"][name]:
        raise ValueError("Changed training group")
    return load(path,[json_hash(cfg),name])["weights"]


def cases(spec,stage):
    if stage not in ("cv","dep30"):
        data = scenarios(spec,stage)
        return data,partitions(stage,data["ids"],data["y"],spec)
    data,rows = get_extra(spec,stage)
    classes = np.array([r["name"] for r in rows])
    serials = np.array([r["serial"] for r in rows])
    angles = np.array([r["depression"] for r in rows])
    groups = [("all",np.ones(len(rows),bool))]
    groups.extend((v,classes==v) for v in sorted(set(classes)))
    for v in sorted(set(serials)):
        groups.append(("serial_"+v,serials==v))
        if stage=="cv":
            for a in sorted(set(angles)):
                groups.append((v+"_"+a,(serials==v)&(angles==a)))
    return data,groups


def verify_case(data,chips,stage,name,weights,meta):
    path = DEST/stage/(name+".pt")
    identity = [json_hash(meta),stage,name,json_hash(data["ids"])]
    if not valid(path,identity):
        ids,y = data["ids"],data["y"]
        t.check_precision(weights)
        arr = weights.numpy().astype(np.int64)
        s,m,_ = t.integer_margins(torch.from_numpy(chips),y,weights,(8,))
        ref = [dict(sample=k,label=int(y[i]),raw_clean=int(s[i].argmax()),margin8=int(m[8][i]))
               for i,k in enumerate(ids)]
        output = verify(chips,y.numpy(),ids,arr,ref,stage,name)
        check_data(output,data["raw"],y,weights)
        for i,r in enumerate(output["rows"]):
            if r["status"]=="open":
                detail = verify_open(t.crop(data["raw"][i:i+1],SIZE)[0].numpy(),arr,int(y[i]))
                if detail["both_strict"]:
                    r["status"] = "robust"
                r["detail"] = detail
        output.update(margin=m[8],clean=s.argmax(1))
        save(path,output,identity)
    results = load(path,identity)
    check_data(results,data["raw"],data["y"],weights)
    if [r["sample"] for r in results["rows"]]!=data["ids"]:
        raise ValueError("Unexpected sample order")
    return results


def run():
    init("cpu",.1)
    start = time.monotonic()
    spec = source()
    info = dict(source=json_hash(spec),bases=read(DOC/"template_protocol.json")["hashes"],
                controls=read(DOC/"appearance_protocol.json")["hashes"],radius=8,
                external=read(DOC/"external_protocol.json")["checks"],
                code={q.name:file_hash(q) for q in (Path(__file__),Path(box.__file__),
                      Path(__file__).with_name("template_verify.py"),Path(__file__).with_name("boundary_audit.py"))})
    tables,delta,per_image = [],[],[]
    primary = csv_rows(DOC/"box_final.csv")
    for stage in STAGES:
        data,groups = cases(spec,stage)
        chips = t.to_pixels(data["raw"],SIZE).numpy()
        status = {}
        for name in (*BASES,*MODES):
            w = load_bank(spec,name)
            case = verify_case(data,chips,stage,name,w,info)
            state = np.array([r["status"] for r in case["rows"]])
            status[name] = state
            clean = case["clean"]==data["y"]
            if not np.array_equal(clean.numpy(),state!="clean_error"):
                raise ValueError("Mismatched clean hits")
            if stage in ("test","vv") and name in BASES:
                expected, = [r for r in primary if r["stage"]==stage and r["bank"]==name and r["subset"]=="all"]
                if int(expected["robust"])!=int((state=="robust").sum()):
                    raise ValueError("Different verified population")
            for subset,mask in groups:
                n = int(mask.sum())
                counts = Counter(state[mask].tolist())
                if not n:
                    raise ValueError("Empty holdout")
                tables.append(dict(stage=stage,method=name,subset=subset,n=n,templates=w.shape[1],
                                   clean=round(100*(1-counts["clean_error"]/n),4),
                                   conservative=round(100*float(t.certified(case["margin"])[mask].double().mean()),4),
                                   lower=round(100*counts["robust"]/n,4),
                                   upper=round(100*(counts["robust"]+counts["open"])/n,4),
                                   robust=counts["robust"],open=counts["open"],witness=counts["error"],
                                   clean_error=counts["clean_error"]))
        symbols = {"robust":"R","clean_error":"C","error":"E","open":"?"}
        for i,sid in enumerate(data["ids"]):
            per_image.append(dict(stage=stage,sample=sid,label=int(data["y"][i]),
                                  **{n:symbols[v[i]] for n,v in status.items()}))
        for name,v in status.items():
            if name=="angle":
                continue
            for sub,mask in groups:
                delta.append(dict(stage=stage,method="angle",ref=name,subset=sub,
                                  **contrast(status["angle"][mask]=="robust",v[mask]=="robust")))
        print(stage,since(start),flush=True)
    write_rows(DOC/"appearance_results.csv",tables)
    write_rows(DOC/"appearance_paired.csv",delta)
    write_rows(DOC/"appearance_status.csv",per_image)
    atomic_json(DOC/"appearance_run.json",info)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
