"""Compare final image edits with paired or different training seeds on identical inputs."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,atomic_json,file_hash,init,json_hash,source
from data import evaluation,since,write_rows
from report import fixed_scores,interval
from systems import resolve_system

SEEDS = range(8101,8111)
NAMES = {("extra_" if seed>8103 else "")+f"image_{mode}_{seed}":(mode,seed)
         for mode in ("near","same") for seed in SEEDS}


def groups():
    parts = defaultdict(list)
    for left,right in combinations(range(len(NAMES)),2):
        a,i = list(NAMES.values())[left]
        b,j = list(NAMES.values())[right]
        key = a+"_different_seed" if a==b else "cross_paired" if i==j else "cross_different_seed"
        parts[key].append((left,right))
    if sorted(map(len,parts.values()))!=[10,45,45,90]:
        raise ValueError("Incorrect model pairs")
    return parts


def measured(delta):
    if not torch.isfinite(delta).all() or delta.abs().max()>8.0001:
        raise ValueError("Unexpected edit amplitude")
    m = delta.flatten(2)
    dim = m.size(2)
    gram = torch.bmm(m,m.transpose(1,2))/dim
    sq = gram.diagonal(dim1=1,dim2=2)
    if sq.min()<=0:
        raise ValueError("Inactive correction")
    distance = (sq[:,:,None]+sq[:,None,:]-2*gram).clamp_min(0).sqrt()
    cosine = gram/(sq.sqrt()[:,:,None]*sq.sqrt()[:,None,:])
    return dict(cosine=cosine,rms_distance=distance)


@torch.no_grad()
def run():
    init("cpu",.1)
    torch.set_num_threads(5)
    spec = source()
    start = time.monotonic()
    d = evaluation(spec)
    models,hashes = [],{}
    for name in NAMES:
        _,net,digest = resolve_system(name,spec,None,"cpu")
        models.append(net)
        hashes[name] = digest
    ids,y,records = fixed_scores(spec,"test",list(NAMES))
    if ids!=d["ids"] or not np.array_equal(y,d["y"].numpy()):
        raise ValueError("Different test cohort")
    categories = groups()
    obs,summary,pairs = [],[],[]
    for route in ("pgd","aa","clean"):
        raw = []
        for z in d[route].split(32):
            diff = torch.stack([net(z)-z for net in models],1)*255
            raw.append(measured(diff.double()))
        matrices = {k:torch.cat([v[k] for v in raw]).numpy() for k in raw[0]}
        pred = np.stack([records[n][route]["pred"] for n in NAMES],axis=1)
        matrices["different_decision"] = pred[:,:,None]!=pred[:,None,:]
        matrices["different_hit"] = (pred[:,:,None]==y[:,None,None])!=(pred[:,None,:]==y[:,None,None])
        for key,values in matrices.items():
            means = {}
            for cat,indices in categories.items():
                a,b = zip(*indices)
                means[cat] = values[:,a,b].mean(1)
                for i,j in indices:
                    pairs.append(dict(route=route,metric=key,group=cat,method=list(NAMES)[i],ref=list(NAMES)[j],
                                      n=len(ids),mean=float(values[:,i,j].mean())))
            for sub,m in (("all",np.ones(len(y),bool)),("BMP2",y==1),("T72",y==7)):
                contrast = means["cross_paired"]-(means["near_different_seed"]+means["same_different_seed"])/2
                lo,hi = interval(contrast[m])
                summary.append(dict(route=route,subset=sub,metric=key,n=int(m.sum()),
                       **{k:float(v[m].mean()) for k,v in means.items()},
                       delta=float(contrast[m].mean()),low=lo/100,high=hi/100))
            for j,s in enumerate(ids):
                obs.append(dict(sample=s,label=int(y[j]),route=route,metric=key,**{k:float(v[j]) for k,v in means.items()}))
        print(route,since(start),flush=True)
    write_rows(DOC/"paired_edits.csv",summary)
    write_rows(DOC/"paired_edits_pairs.csv",pairs)
    write_rows(DOC/"paired_edits_images.csv",obs)
    atomic_json(DOC/"paired_edits_protocol.json",dict(source=json_hash(spec),code=file_hash(Path(__file__)),
        models=hashes,device="cpu",decisions="archived CUDA",seconds=since(start),n=len(ids),ids=json_hash(ids)))


if __name__=="__main__":
    run()
