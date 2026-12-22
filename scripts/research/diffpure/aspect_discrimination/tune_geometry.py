"""Paired norm-matched replay to explain fixed-input changes after short continuation."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from paths import DOC,OUT,atomic_json,classifier,file_hash,init,json_hash,source
from data import evaluation,load,save,since,valid,write_rows
from report import contrast,fixed_scores
from systems import resolve_system
from adversarial_tune import MODES,SOURCES,names
from edit_audit import BATCH,classify

FOLDER = OUT/"tune_geometry"


def match_edits(z,first,second):
    """Shrink each pair to the smaller L2. No rescaling up, no new clipping."""
    a,b = first-z,second-z
    u,v = a.flatten(1),b.flatten(1)
    na,nb = u.norm(dim=1),v.norm(dim=1)
    if not (torch.minimum(na,nb)>0).all() or max(float(u.abs().max()),float(v.abs().max()))>8/255+2e-6:
        raise ValueError("Inactive or over-budget edit")
    floor = torch.minimum(na,nb)
    x = (z+a*(floor/na)[:,None,None,None]).clamp(0,1)
    y = (z+b*(floor/nb)[:,None,None,None]).clamp(0,1)
    for r in (x,y):
        torch.testing.assert_close((r-z).flatten(1).norm(dim=1),floor,rtol=2e-5,atol=2e-5)
    return x,y,dict(cosine=F.cosine_similarity(u,v,dim=1),ratio=nb/na,
                    distance=(u-v).square().mean(1).sqrt()*255)


@torch.no_grad()
def run():
    init("cpu",.1)
    torch.set_num_threads(5)
    spec = source()
    d = evaluation(spec)
    base = classifier(spec,"cpu")
    keys = names("image")
    ids,labels,ref = fixed_scores(spec,"test",keys)
    if ids!=d["ids"] or not np.array_equal(labels,d["y"].numpy()):
        raise ValueError("Incorrect test split")
    outputs,summary,paired,checks = [],[],[],[]
    config = dict(source=json_hash(spec),ids=json_hash(ids),seed=8101,device="cpu",batch=BATCH,
            code={p.name:file_hash(p) for p in (Path(__file__),Path(__file__).with_name("edit_audit.py"))},
            hashes={n:file_hash(OUT/"tune"/(n+".pt")) for n in keys})
    start = time.monotonic()
    for route in ("pgd","aa","clean"):
        for mode in MODES:
            models = {s:f"tune_image_{s}_{mode}_8101" for s in SOURCES}
            tag = [json_hash(config),route,mode]
            path = FOLDER/f"{route}_{mode}.pt"
            if not valid(path,tag):
                z = d[route]
                v = {}
                for s,name in models.items():
                    _,net,digest = resolve_system(name,spec,base,"cpu")
                    if digest!=config["hashes"][name]:
                        raise ValueError("Model digest mismatch")
                    v[s] = torch.cat([net(x) for x in z.split(BATCH)])
                v["small_bare"],v["small_chain"],info = match_edits(z,v["bare"],v["chain"])
                stats = {k:classify(base,x,z,d["raw"]) for k,x in v.items()}
                save(path,dict(stats=stats,info=info),tag)
                del v,stats
            cache = load(path,tag)
            pred = {k:s["pred"].numpy() for k,s in cache["stats"].items()}
            hits = {k:v==labels for k,v in pred.items()}
            measures = {k:v.numpy() for k,v in cache["info"].items()}
            for s,name in models.items():
                other = ref[name][route]["pred"]
                checks.append(dict(route=route,model=name,mismatch=int((other!=pred[s]).sum())))
            for group,m in (("all",np.ones(len(ids),bool)),("BMP2",labels==1),("T72",labels==7)):
                row = dict(route=route,mode=mode,subset=group)
                summary.append(dict(**row,n=int(m.sum()),**{k:float(x[m].mean()) for k,x in measures.items()},
                    chain_smaller=int((measures["ratio"][m]<1).sum()),
                    **{k:float(h[m].mean()*100) for k,h in hits.items()},
                    **{k+"_rms":float(r["rms"].numpy()[m].mean()) for k,r in cache["stats"].items()}))
                for a,b in (("chain","bare"),("small_chain","small_bare"),("small_bare","bare"),("chain","small_chain")):
                    paired.append(dict(**row,a=a,b=b,**contrast(hits[a][m],hits[b][m])))
            for i,s in enumerate(ids):
                outputs.append(dict(mode=mode,route=route,sample=s,label=int(labels[i]),
                                    **{k:int(p[i]) for k,p in pred.items()},
                                    **{k:float(p[i]) for k,p in measures.items()}))
            print(route,mode,since(start),flush=True)
    for name,rows in (("summary",summary),("paired",paired),("pred",outputs)):
        write_rows(DOC/f"tune_geometry_{name}.csv",rows)
    atomic_json(DOC/"tune_geometry_protocol.json",dict(config=config,cuda=checks,seconds=since(start)))


if __name__=="__main__":
    run()
