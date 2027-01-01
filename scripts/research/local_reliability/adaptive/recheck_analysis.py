"""重算补充小样本的正确数、图像指标、干净图误改和配对区间。仅需 NumPy。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from scripts.research.local_reliability.adaptive import analyze as a

BASE = a.BASE.parent/"recheck"
N = 40
FOUR = ["resnet18/pgd_8_255","vit_tiny_patch16/pgd_8_255",
        "resnet18/pgd_4_255","vit_tiny_patch16/pgd_4_255"]
COMPARE = ["positive120","local120","contrast120","path119","restart63","direct63","raw"]


def check():
    record = json.loads((BASE/"protocol.json").read_text(encoding="utf8"))
    prior = json.loads((a.BASE/"protocol.json").read_text(encoding="utf8"))
    history = json.loads((a.BASE.parents[1]/"results/test/protocol.json").read_text(encoding="utf8"))["meta"]
    other = a.BASE.parents[2]/"diffpure/mstar_linear/cross_attack/results/protocol.json"
    blocked = (prior["excluded_sample200"]+json.loads(other.read_text(encoding="utf8"))["ids"]
               +history["ids"]+prior["identity"]["cohort"]["ids"])
    cohort = prior["identity"]["cohort"]
    readers, methods, groups = record["reader_order"],record["methods"],record["groups"]
    labels = np.array(record["labels"])
    if (a.digest(prior["identity"]) != record["prior_protocol"] or record["prior_protocol"] != prior["protocol_sha256"]
            or set(methods) != {"path63",*COMPARE} or len(methods)!=8
            or groups != prior["identity"]["opts"]["routes"] or len(groups)!=8
            or len(set(blocked+record["ids"])) != 840 or a.digest(blocked)!=record["blocked"]
            or a.digest(record["ids"]) != record["ids_sha256"]
            or record["ids_sha256"] != "10000ebd0cccd5229f1d71db6cdc4e7c1126d86c21f3e184ccb01d4901d23a92"
            or record["step"] != 63 or record["reader_order"] != cohort["reader_order"]
            or record["field_sha256"] != prior["field_sha256"][:4]
            or record["replay_per_group"] != 10 or not np.array_equal(labels,np.tile(np.arange(10),4))):
        raise ValueError("原片、随机场或实验版本不一致")
    pred, metrics = {}, {}
    with (BASE/"per_image.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            group, name, i = r["group"], r["method"], int(r["index"])
            key = group, name
            if group not in groups or name not in methods or not 0<=i<N or labels[i]!=int(r["label"]):
                raise ValueError("编号或标签有误")
            if key not in pred:
                pred[key] = np.full((N,len(readers)), -1)
                metrics[key] = np.full((N,len(a.QUALITY)), np.nan)
            if pred[key][i,0]>=0:
                raise ValueError("重复样本")
            pred[key][i] = [int(z) for z in r["predictions"].split("|")]
            metrics[key][i] = [float(r[k]) for k in a.QUALITY]
    if (len(pred) != len(methods)*len(groups) or any(v.min()<0 or v.max()>9 for v in pred.values())
            or any(not np.isfinite(v).all() for v in metrics.values())):
        raise ValueError("逐片表不完整")
    good = {k:v == labels[:,None] for k,v in pred.items()}
    for g in groups[1:]:
        source = readers.index(g.split("/")[0])
        if good[g,"raw"][:,source].sum() != record["correct"][g]:
            raise ValueError("与攻击缓存不一致")
    return labels, readers, methods, groups, good, metrics


def main(verify):
    labels, readers, methods, groups, hits, metrics = check()
    weights = a.samples(labels)
    out, pairs, clean = [], [], []
    for name in methods:
        for col, reader in enumerate(readers):
            old, new = [hits["clean",key][:,col] for key in ("raw",name)]
            clean.append(dict(method=name,reader=reader,n=N,original=int(old.sum()),final=int(new.sum()),
                              broken=int((old&~new).sum()),fixed=int((~old&new).sum())))
    sections = {g:[g] for g in groups}
    sections.update(four_pgd=FOUR, others=[g for g in groups[1:] if g not in FOUR], seven=groups[1:])
    for group,keys in sections.items():
        data = {}
        for name in methods:
            values = []
            for k in keys:
                correct = hits[k,name]
                source = 0 if k == "clean" else readers.index(k.split("/")[0])
                target = correct[:,source]
                values.append(np.column_stack([target,(correct.sum(1)-target)/3,correct.all(1),metrics[k,name]]))
            arr = np.stack(values)
            data[name] = arr
            out.append(dict(group=group,method=name,n_ids=N,draws=len(keys),correct=int(arr[:,:,0].sum()),
                            **dict(zip(a.MEASURES,arr.mean((0,1)),strict=True))))
        for ref in COMPARE:
            diff = data["path63"]-data[ref]
            delta = a.effects(diff.mean(0),weights)
            passes = (ref=="positive120" and round(float(delta["accuracy_lo"]),12)>-.03
                      and delta["ssim_lo"]>0 and delta["rmse_hi"]<0)
            pairs.append(dict(group=group,left="path63",right=ref,n_ids=N,draws=len(keys),
                              wins=int((diff[:,:,0]>0).sum()),losses=int((diff[:,:,0]<0).sum()),
                              improved_quality=int(((diff[:,:,3]>0)&(diff[:,:,4]<0)).sum()),
                              passes=int(passes) if ref=="positive120" else "",**delta))
    for file,rows in [("clean",clean),("summary",out),("paired",pairs)]:
        a.save_or_check(file,rows,verify,base=BASE)
        print(file,len(rows),"verified" if verify else "saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
