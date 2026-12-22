"""Offline diagnostic: is there extra measured aspect information in the frozen teacher?"""
import argparse
import time

import numpy as np
import torch

from paths import DOC, OUT, classifier, init, source, split, read
from data import write_rows, evaluation
from fit import get_records, sample_pairs
from report import csv_rows,interval
from extra import spatial_encoder
from advpur.research.diffpure.aspect_discrimination.features import unit
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors, distance


@torch.no_grad()
def run(device):
    init(device,.13)
    spec=source()
    model=classifier(spec,device)
    tr=split(spec,"train")
    catalog=get_records()
    raw,y,ids=zip(*(tr[i] for i in range(len(tr))))
    if list(ids)!=[r["sample"] for r in catalog]:
        raise ValueError("Wrong teacher sample order")
    pack=evaluation(spec)
    meta={r["sample"]:r for r in csv_rows(DOC/"soc_angles.csv")}
    ta=np.array([r["az"] for r in catalog])
    aa=np.array([float(meta[s]["az"]) for s in pack["ids"]])
    angle=distance(aa[:,None],ta[None,:])
    allowed=np.array(y)[None,:]==pack["y"].numpy()[:,None]
    group=neighbors(catalog)

    def extract(x):
        parts=[spatial_encoder(model,b.to(device)) for b in x.split(64)]
        return [torch.cat([f[k] for f in parts]) for k in (0,1)]

    teacher=extract(torch.stack(raw))
    choices,rows=sample_pairs(catalog,group,teacher[0],8101,device)
    if [r["sha256"] for r in rows]!=[r["sha256"] for r in csv_rows(OUT/"pairing_8101.csv")]:
        raise ValueError("Unexpected pair sequence")
    train_rows,test_rows=[],[]
    for layer,h0 in zip(("L4","L3spatial"),teacher):
        h=unit(h0)
        # Compare exact train pairs under a shared, untouched clean teacher.
        for mode in group:
            similarities=[]
            for idx in choices[mode]:
                similarities.append((h*h[idx]).sum(1))
            score=torch.stack(similarities)
            train_rows.append(dict(layer=layer,kind=mode,mean=float(score.mean()),sd=float(score.std()),
                                   n=score.numel()))
    mask=torch.from_numpy(allowed).to(device)
    near=torch.from_numpy(allowed & (angle<=5)).to(device)
    far=torch.from_numpy(allowed & (angle>=80) & (angle<=100)).to(device)
    for route,src in (("raw",pack["raw"]),("clean",pack["clean"]),("pgd",pack["pgd"]),("aa",pack["aa"])):
        feats=extract(src)
        for layer,h,ref in zip(("L4","L3spatial"),feats,teacher):
            sim=unit(h) @ unit(ref).T
            same=sim.masked_fill(~mask,-torch.inf)
            best=same.argmax(1).cpu().numpy()
            degrees=angle[np.arange(len(best)),best]
            top=sim.argmax(1).cpu().numpy()
            nearest_class=(np.array(y)[top]==pack["y"].numpy())
            # No test labels are used to generate the classifier outputs. Retrieval is an offline probe.
            margins=(sim*near).sum(1)/near.sum(1).clamp_min(1)-(sim*far).sum(1)/far.sum(1).clamp_min(1)
            both=(near.any(1)&far.any(1)).cpu().numpy()
            for subset,selected in [("all",np.ones(len(degrees),bool)),("BMP2",pack["y"].numpy()==1),
                                    ("T72",pack["y"].numpy()==7)]:
                valid=selected&both
                test_rows.append(dict(layer=layer,route=route,subset=subset,n=int(selected.sum()),
                                 matched=int(valid.sum()),mean_near_minus_far=float(margins.cpu().numpy()[valid].mean()),
                                 random_hit5=float((near.sum(1)/mask.sum(1)).cpu().numpy()[selected].mean()),
                                 nearest_hit5=float((degrees[selected]<=5).mean()),
                                 median_degrees=float(np.median(degrees[selected])),
                                 nearest_class_acc=float(nearest_class[selected].mean())))
    write_rows(DOC/"teacher_pairs.csv",train_rows)
    write_rows(DOC/"teacher_retrieval.csv",test_rows)
    for r in test_rows:
        if r["subset"]=="all":
            print(r)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
