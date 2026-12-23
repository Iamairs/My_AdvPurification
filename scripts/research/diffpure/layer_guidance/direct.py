"""Paired direct-gradient check with independent evaluation draws and matched static controls."""
import argparse
import os
import time
from pathlib import Path

import torch

from experiment import (DOC, ROOT, atomic_json, file_hash, gpu_memory, init, json_hash, load,
                        paths, read, restore, save, source, write_rows)
import adaptive
from data import valid
from summarize_adaptive import verify_batch
from advpur.common.attacks import pgd
from advpur.research.diffpure import layer_guidance as lg
from advpur.research.diffpure.aspect_discrimination.chain import Pipeline


def run(device, n, batch, eot):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device,.068)
    spec = source()
    data, ids = adaptive.cohort(spec,n)
    cfg = adaptive.protocol(spec, argparse.Namespace(batch=batch,eot=eot,loss="margin"),ids)
    cfg["guided"] = {p.name:file_hash(p) for p in (Path(__file__),Path(lg.__file__),ROOT/"fit.json",
                                                  ROOT/"lr.pt",ROOT/"robust.pt")}
    cfg.update(deterministic=True, workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],device=device)
    tag = f"direct_det_n{n}_b{batch}_eot{eot}"
    root, dest = ROOT/tag, DOC/tag
    root.mkdir(exist_ok=True,parents=True)
    paths.write_once(root/"protocol.json",cfg)
    refs, pur = restore(spec,device), paths.purifier(spec,device)
    nets = dict(bank=refs.bank, endpoint=lg.Guided(pur,refs,"template"),
                gated=lg.Guided(pur,refs,"gated"),
                inside=lg.Guided(pur,refs,"template",True), ddim=Pipeline(pur,refs.base))
    rows = []
    for name, net in nets.items():
        net.eval()
        for j in range(0,n,batch):
            path = root/name/f"{j:03d}.pt"
            key = [json_hash(cfg),name,j]
            sl = slice(j,j+batch)
            x, y = data["raw"][sl].to(device),data["y"][sl].to(device)
            if not valid(path,key):
                start = time.monotonic()
                grad = adaptive.check(net,x,y,cfg["check"]+j)
                torch.manual_seed(cfg["search"]+j)
                adv = pgd.pgd_eot(net,x,y,cfg["config"])
                pred = adaptive.score(net,dict(clean=x,pgd=data["raw_pgd"][sl].to(device),
                                      aa=data["raw_aa"][sl].to(device),adaptive=adv),
                                      y,cfg["decision"]+j,cfg["repeats"])
                record = dict(ids=ids[sl],y=y.cpu(),grad=grad,adv=adv.cpu(),pred=pred,
                              seconds=round(time.monotonic()-start,2),peak=gpu_memory(device),
                              linf=(adv-x).abs().flatten(1).amax(1).cpu())
                save(path,record,key)
            record = load(path,key)
            verify_batch(record,x.cpu(),y.cpu(),ids[sl],cfg["config"]["epsilon"])
            for i,sid in enumerate(ids[sl]):
                rows.append(dict(method=name,sample=sid,label=int(y[i]),grad=float(record["grad"][i]),
                                 linf=float(record["linf"][i]),**{k:int(v[i]) for k,v in record["pred"].items()}))
            print(name,j,record["seconds"],record["peak"],
                  sum(r["adaptive"]==r["label"] for r in rows if r["method"]==name),flush=True)
    cross = []
    for j in range(0,n,batch):
        for origin in nets:
            r = load(root/origin/f"{j:03d}.pt",[json_hash(cfg),origin,j])
            preds = {}
            for name, net in nets.items():
                torch.manual_seed(cfg["decision"]+j)
                p = pgd.mean_logits(net,r["adv"].to(device),cfg["repeats"]).argmax(1).cpu()
                if name==origin and not torch.equal(p,r["pred"]["adaptive"]):
                    raise ValueError("Unmatched candidate")
                preds[name] = p
            for i,sid in enumerate(r["ids"]):
                cross.append(dict(sample=sid,origin=origin,label=int(r["y"][i]),
                                  **{k:int(v[i]) for k,v in preds.items()}))
    summary = []
    for name in nets:
        sub = [r for r in rows if r["method"]==name]
        if [r["sample"] for r in sub]!=ids:
            raise ValueError("Missing IDs")
        hits = {k:sum(r[k]==r["label"] for r in sub) for k in ("clean","pgd","aa","adaptive")}
        joint = sum(all(r[name]==r["label"] for r in cross if r["sample"]==sid) for sid in ids)
        summary.append(dict(method=name,n=n,**hits,all_five=joint))
        print(summary[-1])
    write_rows(dest/"summary.csv",summary)
    write_rows(dest/"predictions.csv",rows)
    write_rows(dest/"cross.csv",cross)
    atomic_json(dest/"protocol.json",cfg)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",required=True)
    parser.add_argument("--count",type=int,default=20,choices=(10,20,40,100))
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--eot",type=int,default=2)
    a = parser.parse_args()
    run(a.device,a.count,a.batch,a.eot)
