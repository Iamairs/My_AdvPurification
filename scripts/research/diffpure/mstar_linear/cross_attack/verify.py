"""Independent recount from Git-tracked artifacts. Requires only Python's standard library."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[5]
DOC=ROOT/"docs/research/diffpure/mstar_linear/cross_attack"
TABLES=DOC/"results"


def check(condition,message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()


def read(name):
    return json.loads((TABLES/(name+".json")).read_text(encoding="utf-8"))


def table(name):
    with (TABLES/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def verify_tables(records):
    for row in records:
        for key,digest in row["tables"].items():
            check(file_sha(TABLES/(key+".csv"))==digest,"Changed table "+key)
        for name,digest in row.get("code",row.get("evaluator",{})).items():
            check(file_sha(ROOT/name)==digest,"Changed calculation "+name)


def bits(sequence):
    check(len(sequence)==200 and set(sequence)<=set("0123456789"),"Invalid encoded predictions")
    return [int(v)==i%10 for i,v in enumerate(sequence)]


def verify_main():
    protocol,meta,data=read("protocol"),read("evaluation"),read("predictions")
    check(len(protocol["groups"])==20 and len(protocol["readers"])==4 and protocol["n"]==200,
          "Unexpected protocol")
    check(len(set(protocol["ids"]))==200 and sha(protocol["ids"])==protocol["test_ids"],"Changed chip order")
    check(sha(protocol)==meta["inputs"] and sha(data)==meta["predictions"],"Changed inputs or predictions")
    check(set(meta["phases"])=={"first","shared","direct75_120","direct75_20","spatial"},"Incomplete study")
    checks=read("checks")
    check(checks["sample"]==sha(protocol),"Different diagnostic cohort")
    verify_tables([meta,checks])
    for name,columns in (("paired",("contrast","source","attack")),("intervals",("contrast","by","key"))):
        keys=[tuple(row[k] for k in columns) for row in table(name)]
        check(len(set(keys))==len(keys),"Duplicate comparison in "+name)
    for label,entry in meta["protocols"].items():
        check(entry["stamp"]["phase"]==label and entry["stamp"]["protocol"]==sha(protocol),"Run mismatch")
        for name,digest in entry["stamp"]["code"].items():
            check(file_sha(ROOT/name)==digest,"Changed procedure "+name)
    raw_tables=table("readouts")
    source_rows={(row["source"],row["attack"],row["stage"]):row for row in raw_tables
                 if row["source"]==row["reader"]}
    # Ten primary views, three further shared views, four unguided final images and two
    # additional guided images for the fifteen source/attack pairs with a matching regressor.
    expected=20*(10+3+4)+2*15
    check(len(source_rows)==expected and len(raw_tables)==4*expected,"Missing cross-reader comparisons")
    quality={(row["source"],row["attack"],row["stage"]):row for row in table("images")}
    geom={(row["source"],row["attack"],row["stage"]):row for row in table("geometry")}
    check(set(source_rows)==set(quality)==set(geom),"Inconsistent stages")
    for key,row in source_rows.items():
        reader,attack,stage=key
        clean=data[reader+"/clean"]
        adv=data[reader+"/"+attack]
        for h in ("original","probe"):
            for suffix,value in (("_clean",clean),("",adv)):
                check(sum(bits(value[stage][h]))==int(row[h+suffix]),"Incorrect "+str(key))
        ordinary=bits(clean["raw"]["original"])
        attacked=bits(adv["raw"]["original"])
        final=bits(adv[stage]["original"])
        expected=sum(x and not y and z for x,y,z in zip(ordinary,attacked,final,strict=True))
        check(expected==int(quality[key]["recovered"]),"Recovered count "+str(key))
        if "target" in adv[stage]:
            check(sum(bits(adv[stage]["target"]))==int(quality[key]["reference"]),"Wrong target")
        a,b=bits(clean[stage]["probe"]),bits(adv[stage]["probe"])
        n=sum(x and not y for x,y in zip(a,b,strict=True))
        check(n==int(geom[key]["crossed"]),"Boundary crossing "+str(key))
        check(sum(a)-sum(b)==int(geom[key]["crossed"])-int(geom[key]["fixed"]),"Decision identity")
    for row in table("interventions"):
        measured=data[row["source"]+"/"+row["attack"]]["offline"]
        for name,code in measured.items():
            check(sum(bits(code))==int(row[name]),"Changed offline intervention")
    for row in table("archive"):
        key=row["source"]+"/"+row["attack"]
        original=data[key]["raw"]["original"]
        archived=data[key]["archived"]
        mismatch=sum(a!=b for a,b in zip(archived,original,strict=True))
        check(mismatch==int(row["mismatch"]),"Archived inputs changed")
    for row in table("controls"):
        key=row["source"]+"/"+row["attack"]
        if row["stage"] in ("first","train_zero"):
            check(sum(bits(data[key][row["stage"]]["repeat"]))==int(row["repeat_attacked"]),"Independent field")
    for name in ("precision_cpu","precision_cuda"):
        report=read(name)
        check(report["sample"]==sha(protocol) and report["table"]==file_sha(TABLES/(name+".csv")),
              "Unverified precision check")
        for path,digest in report["code"].items():
            check(file_sha(ROOT/path)==digest,"Precision code mismatch")
    print("PASS 20 routes,",len(source_rows),"source conditions,",len(raw_tables),"reader conditions")
    return protocol,data


def verify_extension(protocol,data):
    info=read("supplement")
    extension=read("supplement_predictions")
    check(sha(extension)==info["prediction_hash"] and info["post_hoc"],"Unexpected supplementary outputs")
    check(info["stamp"]["protocol"]==sha(protocol),"Supplement inputs changed")
    check(len(extension)==32 and len(info["stamp"]["settings"]["lower"])==12,"Incomplete dose checks")
    consistency=read("consistency")
    check(consistency["sample"]==sha(protocol),"Supplementary comparison sample changed")
    verify_tables([info,consistency])
    for name,digest in info["stamp"]["code"].items():
        check(file_sha(ROOT/name)==digest,"Changed supplement procedure "+name)
    additions={"over100","over140","matched140","weak140"}
    prior={route:dict(**{k:v for k,v in entry.items() if k!="read"},
                      read={k:v for k,v in entry["read"].items() if k not in additions})
           for route,entry in extension.items()}
    check(sha(prior)==info["prior_replay"],"Prior supplemental controls not reproduced")
    for row in table("supplement"):
        key=row["source"]+"/"+row["attack"]
        tag=row["stage"]
        seq=extension[key]["read"][tag]
        check(sum(bits(seq))==int(row["probe"]),"Changed supplemental decision")
        if key in data and tag in data[key]:
            check(seq==data[key][tag]["probe"],"Overlapping main results differ")
    for row in table("substitutions"):
        key=row["source"]+"/"+row["attack"]
        for name,code in extension[key]["controls"][row["stage"]].items():
            check(sum(bits(code))==int(row[name]),"Incorrect substitution totals")
    for row in table("all_attacks"):
        family=row["family"]
        attacks=[attack for attack in protocol["attacks"] if family=="all"
                 or (family=="linf")==attack.endswith("255")]
        masks=[]
        for reader in protocol["readers"]:
            hits=[bits(data[reader+"/"+a][row["stage"]][row["head"]]) for a in attacks]
            mask=[all(case) for case in zip(*hits,strict=True)]
            check(sum(mask)==int(row[reader]),"Changed joint attack count")
            masks.append(mask)
        check(sum(all(v) for v in zip(*masks,strict=True))==int(row["all_joint"]),"Joint reader error")
    print("PASS per-chip intersections for",len(table("all_attacks")),"rows")
    print("PASS 12 additional low-budget groups and supplementary controls")


def verify_examples(protocol,data):
    record=read("examples")
    check(record["protocol"]==sha(protocol) and record["table"]==file_sha(TABLES/"examples.csv"),
          "Example identities changed")
    for path,digest in record["code"].items():
        check(file_sha(ROOT/path)==digest,"Changed example procedure "+path)
    check(hashlib.sha256((DOC/"figures"/"examples.png").read_bytes()).hexdigest()==record["image"],
          "Changed example figure")
    examples=table("examples")
    check(len(examples)==45,"Expected nine views of five originals")
    for row in examples:
        i=int(row["index"])
        check(row["id"]==protocol["ids"][i] and row["label"]==protocol["classes"][i%10],"Bad example index")
        name=row["stage"]
        route=row["source"]+"/"+("clean" if name=="clean" else row["attack"])
        stage={"clean":"raw","guided":"shared_guided"}.get(name,name)
        for head in ("original","probe"):
            check(protocol["classes"][int(data[route][stage][head][i])]==row[head],"Wrong class label")
    print("PASS 45 displayed images and 90 classification labels")


if __name__=="__main__":
    inputs,decisions=verify_main()
    verify_extension(inputs,decisions)
    verify_examples(inputs,decisions)
