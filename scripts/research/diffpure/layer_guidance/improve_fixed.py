"""Factor the fixed-cache change into bank, guidance rule and sampling effects."""
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (atomic_json, evaluation, file_hash, gpu_memory, init, read, restore,
                        source, write_rows)
from improve_bank import DEST, restore_selected, t, cg
from summarize_adaptive import matched


@torch.no_grad()
def run(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device,.04)
    start = time.monotonic()
    spec = source()
    refs = restore(spec,device)
    banks, choice = restore_selected(spec)
    selected = t.TemplateClassifier(banks[choice]).to(device)
    data = evaluation(spec)
    if data["ids"]!=spec["ids"]["test"]:
        raise ValueError("Non-identical test cohort")
    methods = dict(original_constant=(refs.bank,"constant"),original_new=(refs.bank,"continuous"),
                   selected_constant=(selected,"constant"),selected_new=(selected,"continuous"),
                   no_ddim=(selected,"continuous"))
    models = {k:cg.Continuous(refs.base,b,refs.centroids,mode=m) for k,(b,m) in methods.items()}
    rows,summary = [],[]
    for route,key in (("clean","raw"),("pgd","raw_pgd"),("aa","raw_aa")):
        pack = []
        for j in range(0,len(data["ids"]),32):
            sl = slice(j,j+32)
            x,z,y = [data[k][sl].to(device) for k in (key,route,"y")]
            pred = dict(label=y,ddim=refs.base(z).argmax(1),selected=selected(x).argmax(1))
            for name,model in models.items():
                ref = x if name=="no_ddim" else z
                result = model.edit(x,ref)
                logits = refs.base(result)
                if (not torch.isfinite(logits).all() or (result-ref).abs().max()>6/255+2e-6
                        or result.min()<0 or result.max()>1):
                    raise ValueError("Bad image or logits")
                pred[name] = logits.argmax(1)
                pred[name+"_rms"] = (result-ref).flatten(1).square().mean(1).sqrt()*255
            cpu = {k:v.tolist() for k,v in pred.items()}
            pack.extend(dict(sample=sid,route=route,**{k:v[i] for k,v in cpu.items()})
                        for i,sid in enumerate(data["ids"][sl]))
        rows.extend(pack)
        names = ["ddim","selected",*methods]
        hits = {m:[r[m]==r["label"] for r in pack] for m in names}
        for m in names:
            rms = sum(r[m+"_rms"] for r in pack)/len(pack) if m in methods else ""
            for baseline in dict.fromkeys(["ddim","selected","selected_constant","original_constant"]):
                summary.append(dict(route=route,method=m,ref=baseline,correct=sum(hits[m]),rms=rms,
                                    **matched(hits[m],hits[baseline])))
        print(route,{k:sum(v) for k,v in hits.items()},gpu_memory(device),flush=True)
    write_rows(DEST/"fixed.csv",summary)
    write_rows(DEST/"fixed_images.csv",rows)
    atomic_json(DEST/"fixed_protocol.json",dict(selected=choice,device=device,deterministic=True,
                reference=read(DEST/"selection.json")["hash"],code=file_hash(Path(__file__)),
                batch=32,seconds=time.monotonic()-start,peak=gpu_memory(device)))


if __name__=="__main__":
    run(sys.argv[1])
