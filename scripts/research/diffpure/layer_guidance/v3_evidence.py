"""Audit serialized candidate matrices, simultaneous paired intervals and decision reversals."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from scipy.stats import beta

from experiment import json_hash, read, write_rows
from v3_cache import DEST
from v3_chain import NAMES
from v3_cohort import read_rows


def exact_bounds(successes, n, tail):
    if not 0<=successes<=n or n<1:
        raise ValueError("Invalid counts")
    return (0. if successes==0 else beta.ppf(tail,successes,n-successes+1),
            1. if successes==n else beta.ppf(1-tail,successes+1,n-successes))


def simultaneous(saved,harmed,n,count):
    # Union bound for two multinomial cell probabilities x two tails x all comparisons.
    a,b = exact_bounds(saved,n,.05/(4*count))
    c,d = exact_bounds(harmed,n,.05/(4*count))
    return round(100*(a-d),4), round(100*(b-c),4)


def verified(path):
    protocol = read(path/"protocol.json")
    done = read(path/"complete.json")
    ids = protocol["ids"]
    rows = read_rows(path/"outputs.csv")
    if (done["protocol"]!=json_hash(protocol) or len(rows)!=done["rows"]
            or len(rows)!=len(ids)*len(done["origins"])):
        raise ValueError("Unverified matrix")
    result = defaultdict(dict)
    for r in rows:
        key = r["sample"]
        if key not in ids or r["origin"] not in done["origins"] or r["origin"] in result[key]:
            raise ValueError("Duplicate or unknown ID")
        if any(not 0<=int(r[k])<10 for k in (*NAMES,"label")):
            raise ValueError("Invalid class")
        if not 0<=float(r["linf"])<=protocol["radius"]/255+2e-6:
            raise ValueError("Invalid input budget")
        result[key][r["origin"]] = r
    summary = read_rows(path/"summary.csv")[-1]
    if set(result)!=set(ids) or summary["origin"]!="all":
        raise ValueError("Unaligned summary")
    for s in ids:
        if len(set(r["label"] for r in result[s].values()))!=1 or set(result[s])!=set(done["origins"]):
            raise ValueError("Incomplete paired set")
    joint = {s:{k:int(all(r[k]==r["label"] for r in result[s].values())) for k in NAMES} for s in ids}
    for k in NAMES:
        if sum(r[k] for r in joint.values())!=int(summary[k]):
            raise ValueError("Wrong worst-case count")
    return joint,result


def report(path):
    joint,result = verified(path)
    groups = []
    errors = []
    pairs = read_rows(path/"comparisons.csv")
    for r in pairs:
        ref = r["ref"]
        saved = sum(v["learned"]>v[ref] for v in joint.values())
        harmed = sum(v["learned"]<v[ref] for v in joint.values())
        if saved!=float(r["saved"]) or harmed!=float(r["harmed"]):
            raise ValueError("Mismatched paired change")
        lo,hi = simultaneous(saved,harmed,len(joint),len(pairs))
        pp = 100*(saved-harmed)/len(joint)
        groups.append(dict(ref=ref,change=round(pp,4),lower=lo,upper=hi,holm_p=r["holm_p"],
                           reaches_goal=int(pp>=2 and lo>0 and float(r["holm_p"])<.05)))
    for sid,block in result.items():
        first = block["clean"]
        ans = dict(sample=sid,label=first["label"],**joint[sid])
        for method in ("learned","shrink","fusion","risk"):
            ans[method+"_failed_on"] = " ".join(k for k,r in block.items() if r[method]!=r["label"])
            ans[method+"_clean"] = first[method]
        errors.append(ans)
    write_rows(path/"simultaneous.csv",groups)
    write_rows(path/"failures.csv",errors)
    if path.name=="strong_8":
        main,_ = verified(path.parent/"confirm_8")
        rows = []
        for k in NAMES:
            rows.append(dict(method=k,n=len(joint),main=sum(main[s][k] for s in joint),
                             strong=sum(joint[s][k] for s in joint),
                             joint=sum(main[s][k]*joint[s][k] for s in joint),
                             new_errors=sum(main[s][k]>joint[s][k] for s in joint)))
        write_rows(path/"convergence.csv",rows)
    print(path.name,len(joint),groups[0],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    report(DEST/"chain"/parser.parse_args().name)
