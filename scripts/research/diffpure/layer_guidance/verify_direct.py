"""Reconcile adaptive outcomes against the gated branch and the static bank."""
import csv
from collections import Counter

import torch

from experiment import DOC, ROOT, init, json_hash, load, read, restore, source, write_rows
import adaptive
from summarize_adaptive import verify_batch


def main():
    init("cpu", .1)
    spec = source()
    tag = "direct_det_n20_b4_eot2"
    root, dest = ROOT/tag, DOC/tag
    cfg = read(root/"protocol.json")
    data, ids = adaptive.cohort(spec,len(cfg["ids"]))
    if ids!=cfg["ids"] or json_hash(spec)!=cfg["source"] or cfg!=read(dest/"protocol.json"):
        raise ValueError("Wrong experiment")
    refs = restore(spec,"cpu")
    with (dest/"cross.csv").open(encoding="utf-8") as stream:
        cross = {(r["sample"],r["origin"]):r for r in csv.DictReader(stream)}
    with (dest/"summary.csv").open(encoding="utf-8") as stream:
        scores = list(csv.DictReader(stream))
    methods = [r["method"] for r in scores]
    if len(cross)!=len(ids)*len(methods):
        raise ValueError("Missing candidates")
    rows, matrix = [], []
    for name in methods:
        cnt = Counter()
        for j in range(0,len(ids),cfg["batch"]):
            sl = slice(j,j+cfg["batch"])
            key = [json_hash(cfg),name,j]
            record = load(root/name/f"{j:03d}.pt",key)
            x, y = data["raw"][sl],data["y"][sl]
            verify_batch(record,x,y,ids[sl],cfg["config"]["epsilon"])
            _, clean, natural = refs.template(x)
            _, margin, bank = refs.template(record["adv"])
            for i,sid in enumerate(ids[sl]):
                ref = cross[sid,name]
                if (int(ref["label"])!=int(y[i]) or int(ref[name])!=int(record["pred"]["adaptive"][i])
                        or int(ref["bank"])!=int(bank[i].argmax())):
                    raise ValueError("Replayed label mismatch")
                if clean[i]>0 and int(natural[i].argmax())!=int(bank[i].argmax()):
                    raise ValueError("Stable template label changed")
                for k in methods:
                    cnt[k] += int(ref[k])==int(y[i])
                rows.append(dict(sample=sid,origin=name,clean_bound=float(clean[i]),adv_bound=float(margin[i]),
                                 clean_bank=int(natural[i].argmax()),adv_bank=int(bank[i].argmax()),
                                 label=int(y[i]),candidate_prediction=int(ref[name])))
        matrix.append(dict(origin=name,**dict(cnt),active=sum(r["adv_bound"]>0 for r in rows if r["origin"]==name)))
    for row in scores:
        name = row["method"]
        joint = sum(all(cross[sid,m][name]==cross[sid,m]["label"] for m in methods) for sid in ids)
        if int(row["all_five"])!=joint:
            raise ValueError("Wrong joint result")
    write_rows(dest/"bounds.csv",rows)
    write_rows(dest/"cross_counts.csv",matrix)
    print(matrix)
    print("Clean positive",sum(r["clean_bound"]>0 for r in rows if r["origin"]=="gated"))


if __name__=="__main__":
    main()
