"""Paired replay of the original five candidate sets plus the revised system's own inputs."""
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (ROOT, atomic_json, file_hash, gpu_memory, init, json_hash, load,
                        paths, read, restore, save, source, write_rows)
from improve_bank import DEST, OUT, restore_selected, cg, t
import adaptive
from data import valid
from summarize_adaptive import verify_batch
from advpur.common.attacks import pgd
from advpur.research.diffpure import layer_guidance as lg
from advpur.research.diffpure.aspect_discrimination.chain import ddim

OLD = ROOT/"direct_det_n20_b4_eot2"
ORIGINS = ("bank","endpoint","gated","inside","ddim","continuous")


@torch.no_grad()
def replay(refs, net, x, seed, repeats):
    torch.manual_seed(seed)
    sums = {}
    old, gain = refs(x,"template")
    gated, g = refs(x,"gated")
    for _ in range(repeats):
        noise = torch.randn_like(x)
        torch.randn_like(x)
        z = ddim(net.pur,x,noise)
        for k,r in (("endpoint",lg.refine(refs.base,z,old,gain)),
                    ("gated",lg.refine(refs.base,z,gated,g)),
                    ("continuous",net.edit(x,z))):
            logits = refs.base(r)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite replay")
            sums[k] = sums.get(k,0)+logits
    result = {k:(v/repeats).argmax(1).cpu() for k,v in sums.items()}
    result.update(bank=refs.bank(x).argmax(1).cpu(),selected=net.bank(x).argmax(1).cpu())
    return result


def run(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device,.068)
    spec = source()
    prev = read(OLD/"protocol.json")
    data,ids = adaptive.cohort(spec,len(prev["ids"]))
    if (ids!=prev["ids"] or json_hash(spec)!=prev["source"] or prev["device"]!=device
            or file_hash(Path(lg.__file__))!=prev["guided"]["layer_guidance.py"]
            or file_hash(Path(pgd.__file__))!=prev["code"]["pgd.py"]):
        raise ValueError("Baseline mismatch")
    refs = restore(spec,device)
    banks,choice = restore_selected(spec)
    net = cg.Continuous(refs.base,t.TemplateClassifier(banks[choice]),refs.centroids,
                        paths.purifier(spec,device)).to(device).eval()
    meta = dict(previous=prev, choice=choice, candidates=list(ORIGINS),
                sources={p.name:file_hash(p) for p in (Path(__file__),Path(cg.__file__),OUT/"banks.pt")})
    paths.write_once(OUT/"direct.json",meta)
    bs = prev["batch"]
    rows = []
    for j in range(0,len(ids),bs):
        sl = slice(j,j+bs)
        key = [json_hash(meta),j]
        path = OUT/"direct"/f"{j:03d}.pt"
        x,y = data["raw"][sl].to(device),data["y"][sl].to(device)
        if not valid(path,key):
            start = time.monotonic()
            grad = adaptive.check(net,x,y,prev["check"]+j)
            torch.manual_seed(prev["search"]+j)
            adv = pgd.pgd_eot(net,x,y,prev["config"])
            pred = adaptive.score(net,dict(clean=x,pgd=data["raw_pgd"][sl].to(device),
                    aa=data["raw_aa"][sl].to(device),adaptive=adv),y,prev["decision"]+j,prev["repeats"])
            save(path,dict(ids=ids[sl],y=y.cpu(),grad=grad,adv=adv.cpu(),pred=pred,
                           seconds=round(time.monotonic()-start,2),peak=gpu_memory(device),
                           linf=(adv-x).abs().flatten(1).amax(1).cpu()),key)
        rec = load(path,key)
        verify_batch(rec,x.cpu(),y.cpu(),ids[sl],prev["config"]["epsilon"])
        for i,sid in enumerate(ids[sl]):
            rows.append(dict(sample=sid,label=int(y[i]),grad=float(rec["grad"][i]),
                             linf=float(rec["linf"][i]),**{k:int(v[i]) for k,v in rec["pred"].items()}))
        print(j,rec["seconds"],rec["peak"],sum(r["adaptive"]==r["label"] for r in rows),flush=True)
    write_rows(DEST/"direct.csv",rows)
    cross = []
    for origin in ORIGINS:
        for j in range(0,len(ids),bs):
            sl = slice(j,j+bs)
            if origin=="continuous":
                rec = load(OUT/"direct"/f"{j:03d}.pt",[json_hash(meta),j])
            else:
                rec = load(OLD/origin/f"{j:03d}.pt",[json_hash(prev),origin,j])
            verify_batch(rec,data["raw"][sl],data["y"][sl],ids[sl],prev["config"]["epsilon"])
            path = OUT/"cross"/origin/f"{j:03d}.pt"
            key = [json_hash(meta),origin,j]
            if not valid(path,key):
                pred = replay(refs,net,rec["adv"].to(device),prev["decision"]+j,prev["repeats"])
                save(path,pred,key)
            pred = load(path,key)
            if origin in pred and not torch.equal(pred[origin],rec["pred"]["adaptive"]):
                raise ValueError(f"Original decision mismatch: {origin}, {j}")
            for i,sid in enumerate(ids[sl]):
                cross.append(dict(sample=sid,origin=origin,label=int(rec["y"][i]),
                                  **{k:int(v[i]) for k,v in pred.items()}))
        print(origin,{k:sum(r["label"]==r[k] for r in cross if r["origin"]==origin) for k in pred},flush=True)
    stats = []
    for k in pred:
        row = dict(method=k,n=len(ids))
        for origin in ORIGINS:
            sub = [r for r in cross if r["origin"]==origin]
            if [r["sample"] for r in sub]!=ids:
                raise ValueError("Incomplete comparison")
            row[origin] = sum(r[k]==r["label"] for r in sub)
        for n in (5,6):
            row[f"joint{n}"] = sum(all(r[k]==r["label"] for r in cross
                                      if r["sample"]==sid and r["origin"] in ORIGINS[:n]) for sid in ids)
        stats.append(row)
        print(row)
    write_rows(DEST/"cross.csv",cross)
    write_rows(DEST/"cross_summary.csv",stats)
    atomic_json(DEST/"direct_protocol.json",meta)


if __name__=="__main__":
    run(sys.argv[1])
