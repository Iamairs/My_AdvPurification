"""Standardize the static readouts over comparable serials, classes and azimuth bins.

Standard library only. The raw labels and angles are used for grouping after
inference. No weights, attacks or candidate models are selected here.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT/"docs/research/diffpure/aspect_discrimination/results"
STAGES = ("test","vv","cv","dep30")
METHODS = ("angle","pixels_kpp","texture_balanced")
VERSIONS = ("initial","nominal","worst","window_initial","window_worst")


def rows(name):
    with (DOC/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def write(name,items):
    with (DOC/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def keyed(name):
    d = {}
    for r in rows(name):
        if r["stage"] in STAGES:
            key = r["stage"],r["sample"]
            if key in d:
                raise ValueError(f"Duplicate chip in {name}")
            d[key] = r
    return d


def sector(az):
    return int((az+7.5)//15)%24


def table():
    meta = {}
    for name in ("soc_angles","vv_angles","external_chips"):
        for r in rows(name):
            if r["split"] in STAGES:
                k = r["split"],r["sample"]
                if k in meta:
                    raise ValueError("Duplicate metadata")
                meta[k] = r
    a,m,w = [keyed(name) for name in ("appearance_status","margin_status","window_status")]
    for r in rows("window_boundary"):
        if r["stage"] not in STAGES:
            continue
        row = w[r["stage"],r["sample"]]
        v = {"robust":"R","error":"E"}[r["outcome"]]
        if row[r["method"]] not in ("?",v):
            raise ValueError("Changed initial window status")
        row[r["method"]] = v
    if not set(meta)==set(a)==set(m)==set(w):
        raise ValueError("Inconsistent data")
    out = defaultdict(lambda:defaultdict(list))
    for k,r in meta.items():
        if any(s[k]["label"]!=r["label"] for s in (a,m,w)):
            raise ValueError("Class alignment mismatch")
        group = (k[0],r["name"],r["serial"],int(float(r["depression"])))
        values = {}
        for method in METHODS:
            states = (a[k][method],m[k][method+"_0"],m[k][method+"_8"],
                      w[k][method+"_initial"],w[k][method+"_worst"])
            if not set(states).issubset({"C","E","R"}):
                raise ValueError("Unconfirmed row")
            for version,s in zip(VERSIONS,states):
                values[method,version,"clean"] = int(s!="C")
                values[method,version,"robust"] = int(s=="R")
        out[group][sector(float(r["az"]))].append(values)
    if len(meta)!=9855 or not all(set(g)==set(range(24)) for g in out.values()):
        raise ValueError("Unbalanced angular coverage")
    return out


def contrasts(data):
    # A matched pair compares one physical vehicle with one other acquisition.
    refs = {k[1]:k for k in data if k[0]=="test" and k[-1]==15}
    for k in sorted(data):
        split,cls,serial,dep = k
        ref = refs[cls]
        if split in ("vv","cv") and dep==15:
            if ref[2]==serial:
                raise ValueError("Expected different vehicle")
            yield split+"_change_vehicle_15",ref,k
        if split in ("vv","cv") and dep==17:
            yield split+"_same_vehicle_15_17",(split,cls,serial,15),k
        if split=="dep30":
            if ref[2]==serial:
                yield "soc_same_vehicle_15_30",ref,k
            else:
                yield "cv_same_vehicle_15_30",("cv",cls,serial,15),k


def pct(x):
    return round(100*x,5)


def run():
    data = table()
    keys = [(a,b,c) for a in METHODS for b in VERSIONS for c in ("clean","robust")]
    means = {g:{key:[mean(r[key] for r in bins[i]) for i in range(24)] for key in keys}
             for g,bins in data.items()}
    grouped = defaultdict(lambda:defaultdict(list))
    pairs,overview = [],[]
    for kind,left,right in contrasts(data):
        if left[1]!=right[1] or (left[2]==right[2])!=(left[3]!=right[3]):
            raise ValueError("A comparison changed more than one matching factor")
        grouped[kind][left[1]].append((left,right))
        for key in keys:
            a,b = means[left][key],means[right][key]
            pairs.append(dict(comparison=kind,category=left[1],ref=left[2],serial=right[2],
                              from_deg=left[3],to_deg=right[3],bank=key[0],training=key[1],metric=key[2],
                              ref_n=sum(map(len,data[left].values())),n=sum(map(len,data[right].values())),
                              ref_pct=pct(mean(a)),pct=pct(mean(b)),delta_pp=pct(mean(b)-mean(a)),
                              rising_bins=sum(i<j for i,j in zip(a,b)),falling_bins=sum(i>j for i,j in zip(a,b))))
    for kind,categories in sorted(grouped.items()):
        for key in keys:
            avgs = [mean(mean(mean(means[p[index]][key]) for p in pairs_) for pairs_ in categories.values())
                    for index in (0,1)]
            used = [set(p[i] for v in categories.values() for p in v) for i in (0,1)]
            overview.append(dict(comparison=kind,bank=key[0],training=key[1],metric=key[2],
                                 classes=len(categories),bins=24,ref_serials=len(used[0]),serials=len(used[1]),
                                 ref_n=sum(sum(map(len,data[k].values())) for k in used[0]),
                                 n=sum(sum(map(len,data[k].values())) for k in used[1]),
                                 ref_pct=pct(avgs[0]),pct=pct(avgs[1]),delta_pp=pct(avgs[1]-avgs[0])))
    write("matched_views",overview)
    write("matched_serials",pairs)
    print(len(data),"complete 24-sector panels,",len(pairs)//len(keys),"matched comparisons")


if __name__=="__main__":
    run()
