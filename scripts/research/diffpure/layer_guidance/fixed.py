"""Layer regression detection and fixed-input endpoint guidance. No test tuning."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment import (DOC, ROOT, atomic_json, evaluation, file_hash, gpu_memory, init,
                        read, restore, source, write_rows)
from advpur.research.diffpure import layer_guidance as lg
from audit_transport_geometry import auc
from summarize_adaptive import matched


@torch.no_grad()
def run(device):
    init(device,.10)
    spec = source()
    refs = restore(spec,device)
    base = refs.base
    start = time.monotonic()
    data = evaluation(spec)
    ids = data["ids"]
    if ids != spec["ids"]["test"] or len(ids) != 2425:
        raise ValueError("Wrong test IDs")
    rows, summary, scores, layers = [], [], {}, []
    for route, raw in (("clean","raw"),("pgd","raw_pgd"),("aa","raw_aa")):
        pack = []
        for j in range(0,len(ids),32):
            sl = slice(j,j+32)
            x, z, clean = [data[k][sl].to(device) for k in (raw,route,"raw")]
            feature, logits = lg.encode(base,x,True)
            clean_feature = lg.encode(base,clean,True)[0]
            actual = feature[-1]
            y = data["y"][sl].to(device)
            record = dict(label=y, raw=logits.argmax(1), ddim=base(z).argmax(1))
            for idx, (f, ref) in enumerate(zip(feature,clean_feature)):
                record[f"drift{idx+1}"] = 1-(lg.unit(f)*lg.unit(ref)).sum(1)
            _, bound, bank = refs.template(x)
            record["bound"] = bound
            record["bank"] = bank.argmax(1)
            for name in ("self","lr","robust","template","gated","oracle"):
                if name == "oracle":
                    target, gain = clean_feature[-1], torch.ones_like(bound)
                else:
                    target, gain = refs(x, name)
                record[name+"_fc"] = base.backbone.fc(target).argmax(1)
                record[name+"_mse"] = (target-actual).square().mean(1)
                record[name+"_cos"] = (lg.unit(target)*lg.unit(clean_feature[-1])).sum(1)
                result = lg.refine(base,z,target,gain)
                if not torch.isfinite(result).all() or (result-z).abs().max() > 6/255+2e-6:
                    raise ValueError("Invalid edit")
                record[name] = base(result).argmax(1)
                record[name+"_edit"] = (result-z).flatten(1).square().mean(1).sqrt()*255
            columns = {k:v.cpu().tolist() for k,v in record.items()}
            pack.extend(dict(sample=s,route=route,**{k:v[i] for k,v in columns.items()})
                        for i,s in enumerate(ids[sl]))
        rows.extend(pack)
        y = np.array([r["label"] for r in pack])
        def col(key):
            return np.array([r[key] for r in pack])
        for method in ("raw","ddim","bank","self","lr","robust","template","gated","oracle"):
            hits = col(method)==y
            estimated = method+"_fc" in pack[0]
            target = col(method+"_fc")==y if estimated else hits
            score = col(method+"_mse") if estimated else None
            scores[route,method] = score
            info = dict(route=route, method=method, correct=int(hits.sum()), target_correct=int(target.sum()),
                        target_cos=round(col(method+"_cos").mean(),5) if estimated else "",
                        detection_auc=round(auc(scores["clean",method],score),5)
                        if route!="clean" and method in ("lr","robust") else "",
                        edit=round(col(method+"_edit").mean(),5) if estimated else "",
                        **matched(hits,col("ddim")==y))
            summary.append(info)
            print(route,method,info["correct"],info["target_correct"],info["detection_auc"],flush=True)
        active = col("bound")>0
        layers.append(dict(route=route,n=len(y),positive_bound=int(active.sum()),
                           stable_correct=int((active & (col("bank")==y)).sum()),
                           **{f"drift{i}":round(col(f"drift{i}").mean(),6) for i in range(1,5)}))
    write_rows(DOC/"fixed.csv",summary)
    write_rows(DOC/"layers.csv",layers)
    write_rows(DOC/"fixed_predictions.csv",rows)
    atomic_json(DOC/"protocol.json",dict(train=read(ROOT/"fit.json"),splits=spec["splits"],
                cache=spec["cache"]["run_id"],classes=spec["classifier"]["classes"],
                classifier=spec["classifier"]["sha256"],ema=spec["model"]["sha256"],batch=32,
                steps=4,step_gray=1.5,temperature=.15,gate_width=.25,seconds=time.monotonic()-start,
                hashes={p.name:file_hash(p) for p in (ROOT/"lr.pt",ROOT/"robust.pt",Path(lg.__file__))},
                peak_mib=gpu_memory(device)))


if __name__=="__main__":
    run(sys.argv[1])
