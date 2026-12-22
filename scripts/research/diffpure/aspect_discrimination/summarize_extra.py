"""Audit the independent seeds and ablations, counting each chip once per contrast."""
from __future__ import annotations

import numpy as np

from paths import DOC, OUT, atomic_json, file_hash, json_hash, read, source
from data import load, write_rows
from extra import MORE_SEEDS, REPEAT, SECONDARY, extra_names, settings
from models import SEEDS, EPOCHS
from report import contrast, csv_rows, fixed_scores, main_routes


def name(mode, seed):
    extra = seed in MORE_SEEDS or mode in SECONDARY
    return ("extra_" if extra else "") + f"image_{mode}_{seed}"


def audit(spec):
    cfg = settings(spec)
    key = json_hash(cfg)
    root = OUT/"extra"
    if read(root/"protocol.json") != cfg or read(root/"complete.json")["protocol"] != key:
        raise ValueError("Incomplete model set")
    hashes, rows = {}, []
    for method in extra_names():
        path = root/(method+".pt")
        item = load(path, [key,method])
        if len(item["loss"]) != EPOCHS or not np.isfinite(item["loss"]).all():
            raise ValueError("Invalid training log")
        hashes[method] = file_hash(path)
        rows.append(dict(method=method, seconds=item["seconds"],
                         **{f"loss_{k+1}":v for k,v in enumerate(item["loss"])},
                         **{"val_"+k:v for k,v in item["validation"].items()}))
    write_rows(DOC/"extra_training.csv",rows)
    atomic_json(DOC/"extra_protocol.json",dict(config=cfg, hashes=hashes))


def summarize_seeds(v, w):
    v, w = np.asarray(v,dtype=float), np.asarray(w,dtype=float)
    if v.ndim != 2 or v.shape != w.shape or not min(v.shape):
        raise ValueError("Expected matching seed-by-chip arrays")
    delta = (v-w).mean(1)*100
    return dict(**contrast(v,w),seeds=len(delta),positive=int((delta>0).sum()),negative=int((delta<0).sum()),
                seed_sd_pp=round(float(delta.std(ddof=1)),4) if len(delta)>1 else "",
                worst_pp=round(float(delta.min()),4), best_pp=round(float(delta.max()),4))


def summarize(spec,stage,metrics,differences,per_seed,images):
    names = [name(m,s) for m in REPEAT for s in SEEDS] + extra_names()
    if len(set(names)) != 52:
        raise ValueError("Incorrect model count")
    ids,y,scores = fixed_scores(spec,stage,["ddim",*names])
    meta = {r["sample"]:r for r in csv_rows(DOC/("vv_angles.csv" if stage=="vv" else "soc_angles.csv"))}
    split = "vv" if stage=="vv" else "test"
    if any(meta[k]["split"] != split or int(meta[k]["label"])!=v for k,v in zip(ids,y)):
        raise ValueError("Label or split mismatch")
    if stage=="test" and ids!=spec["ids"]["test"]:
        raise ValueError("Wrong SOC order")
    routes = main_routes(stage)
    hit = {n:{route:rec[route]["pred"]==y for route in routes} for n,rec in scores.items()}
    for key,v in hit.items():
        v["joint"] = np.logical_and.reduce([v[r] for r in routes])
    for route in routes:
        for i,sid in enumerate(ids):
            images.append(dict(stage=stage,sample=sid,label=int(y[i]),route=route,
                               **{n:int(scores[n][route]["pred"][i]) for n in extra_names()}))
    subsets = [("all",np.ones(len(y),bool)),("BMP2",y==1),("T72",y==7)]
    if stage=="vv":
        serials = np.asarray([meta[s]["serial"] for s in ids])
        subsets.extend(("serial_"+s,serials==s) for s in sorted(set(serials)))
    contrasts = [("near","same"), ("near_free","same_free"), ("near","near_free"),
                 ("same","same_free"), ("near_pos","same_pos"), ("near_spatial","same_spatial")]
    for block,seeds,modes in (("original",SEEDS,(*REPEAT,*SECONDARY)),
                              ("replication",MORE_SEEDS,REPEAT),("pooled",SEEDS+MORE_SEEDS,REPEAT)):
        for route in [*routes,"joint"]:
            for subset,mask in subsets:
                base = hit["ddim"][route][mask]
                if not len(base):
                    raise ValueError("Empty subgroup")
                pack = {}
                common = dict(stage=stage,block=block,route=route,subset=subset)
                for mode in modes:
                    v = np.stack([hit[name(mode,s)][route][mask] for s in seeds])
                    pack[mode] = v
                    edit = "" if route=="joint" else round(float(np.mean([
                        scores[name(mode,s)][route]["edit"][mask].mean() for s in seeds])),5)
                    metrics.append(dict(**common,method=mode,seeds=len(seeds),accuracy=round(float(v.mean()*100),4),
                                        edit=edit,**contrast(v,base)))
                for a,b in contrasts:
                    if a not in pack:
                        continue
                    v,w = pack[a],pack[b]
                    differences.append(dict(**common,method=a,ref=b,**summarize_seeds(v,w)))
                    if block!="pooled" and subset=="all":
                        for s,x,z in zip(seeds,v,w):
                            per_seed.append(dict(**common,method=a,ref=b,seed=s,n=len(x),
                                                 correct=int(x.sum()),ref_correct=int(z.sum()),
                                                 saved=int((x>z).sum()),harmed=int((x<z).sum()),
                                                 delta_pp=round(float((x.mean()-z.mean())*100),4)))


def main():
    spec = source()
    audit(spec)
    metrics, differences, per_seed, images = [],[],[],[]
    for stage in ("test","repeat","vv"):
        summarize(spec,stage,metrics,differences,per_seed,images)
    for k,v in (("fixed",metrics),("paired",differences),("seeds",per_seed),("pred",images)):
        write_rows(DOC/f"extra_{k}.csv",v)
    for row in differences:
        if row["stage"]=="test" and row["route"] in ("pgd","aa") and row["subset"]=="all":
            print(*(row[k] for k in ("block","route","method","ref","delta_pp","low","high","positive","seeds")))


if __name__=="__main__":
    main()
