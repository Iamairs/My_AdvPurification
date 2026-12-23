"""Pair the two non-overlapping cohorts. Keep screening, fresh and proven results separate."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from paths import DOC,atomic_json,file_hash
from data import write_rows
from report import csv_rows
from summarize_adaptive import matched
from reproduce import STRESS
from verify_archive import unique,check,read,json_data

DIRECT = ("adaptive_margin_eot4_n100_b20","confirm_margin_eot4_n100_b20")
REPLAYS = ("replay_primary_common","replay_confirm")
STATIC = ("angle","pixels_kpp","texture_balanced")
COMPARISONS = (
    ("image_near_8101","image_same_8101"),("clf_near_8101","clf_same_8101"),
    ("reference_angle","reference_texture_balanced"),
    ("post_angle","post_pixels_kpp"),("post_angle","post_texture_balanced"),
    ("fusion_angle","post_angle"),
    *((name,"ddim") for name in STRESS if name!="ddim"),
    *(("post_"+bank,"static_"+bank) for bank in STATIC),
    ("fusion_angle","static_angle"),("static_angle","static_pixels_kpp"),
    ("static_angle","static_texture_balanced"),
)
ROUTES = ("clean","pgd","aa","margin4","direct_joint","screening","fresh_a","fresh_b","fresh_10",
          "fresh_joint","both_fresh")


def collect():
    static_cases = {r["sample"]:r for r in read("appearance_status") if r["stage"]=="test"}
    static_adv = unique((r for r in read("matched_static_images") if r["loss"]=="margin"),("bank","sample"))
    templates = unique((r for r in read("template_margins") if r["stage"]=="test" and r["bank"]=="angle"),("sample",))
    records = []
    used = set()
    method_hash = {}
    candidate_names = {}
    for i,(direct,replay) in enumerate(zip(DIRECT,REPLAYS)):
        meta = json_data(direct+"/protocol")
        ids = meta["config"]["ids"]
        check(not used.intersection(ids) and len(set(ids))==len(ids)==100,"overlapping cohorts")
        used.update(ids)
        rcfg = json_data(replay+"/protocol")
        check(rcfg["config"]["ids"]==ids,"different replay order")
        preds = unique(read(direct+"/pred"),("method","sample"))
        fresh = unique(read(replay+"/pred"),("method","sample"))
        check(len(preds)==len(fresh)==len(STRESS)*len(ids),"missing prediction")
        for name in STRESS:
            digest = meta["hashes"][name]
            check(method_hash.setdefault(name,digest)==digest==rcfg["methods"][name]["model"],name)
            keys = rcfg["methods"][name]["candidates"]
            check("own_ce" not in keys and candidate_names.setdefault(name,keys)==keys,
                  ("unmatched candidate sets",name))
        for sid in ids:
            row = static_cases[sid]
            label = row["label"]
            cohort = ("primary","confirm")[i]
            for name in STRESS:
                d,r = preds[name,sid],fresh[name,sid]
                check(d["label"]==r["label"]==label,"label mismatch")
                hit = {k:int(d[k]==label) for k in ("clean","pgd","aa")}
                hit["margin4"] = int(d["adaptive"]==label)
                hit["direct_joint"] = min(hit.values())
                hit.update({k:int(r[k]==label) for k in ("screening","fresh_a","fresh_b","fresh_10")})
                hit["fresh_joint"] = min(hit[k] for k in ("clean","pgd","aa","fresh_10"))
                hit["both_fresh"] = min(hit["fresh_a"],hit["fresh_b"])
                records.append(dict(cohort=cohort,method=name,sample=sid,label=label,**hit,verified=""))
            for bank in STATIC:
                s = static_adv[bank,sid]
                status = row[bank]
                check(status in ("R","E","C") and int(s["robust"])==(status=="R")
                      and s["label"]==label and int(s["clean"])==(status!="C"),(sid,bank))
                z = {k:"" for k in ROUTES}
                z.update(clean=int(status!="C"),margin4=int(s["pred"]==label))
                if bank=="angle":
                    q = templates[(sid,)]
                    z.update(pgd=int(q["raw_pgd"]==label),aa=int(q["raw_aa"]==label))
                    check(z["clean"]==(q["raw_clean"]==label),sid)
                records.append(dict(cohort=cohort,method="static_"+bank,sample=sid,label=label,
                                    **z,verified=int(s["robust"])))
    return records


def summarize(records):
    total,paired = [],[]
    for cohort in ("primary","confirm","pooled"):
        rows = [r for r in records if cohort=="pooled" or r["cohort"]==cohort]
        n = 200 if cohort=="pooled" else 100
        ids = [r["sample"] for r in rows if r["method"]=="ddim"]
        check(len(set(ids))==len(ids)==n,cohort)
        table = {}
        for name in [*STRESS,*("static_"+k for k in STATIC)]:
            rr = [r for r in rows if r["method"]==name]
            check([r["sample"] for r in rr]==ids,"unpaired observations")
            table[name] = obs = {}
            numeric = {}
            for k in (*ROUTES,"verified"):
                a = [r[k] for r in rr]
                if "" in a:
                    check(all(v=="" for v in a),(k,name))
                    numeric[k] = ""
                    continue
                obs[k] = np.array(a,dtype=bool)
                numeric[k] = int(obs[k].sum())
            total.append(dict(cohort=cohort,n=n,method=name,**numeric))
        for model,ref in COMPARISONS:
            a,b = table[model],table[ref]
            for route in ("clean","margin4","direct_joint","fresh_a","fresh_b","fresh_10","fresh_joint"):
                if route in a and route in b:
                    paired.append(dict(cohort=cohort,method=model,ref=ref,route=route,ref_route=route,
                                       **matched(a[route],b[route])))
            if "verified" in b:
                for route in (("verified",) if "verified" in a else ("screening","fresh_10")):
                    paired.append(dict(cohort=cohort,method=model,ref=ref,route=route,ref_route="verified",
                                       **matched(a[route],b["verified"])))
    return total,paired


def candidate_stats():
    rows = []
    for cohort,folder in zip(("primary","confirm"),REPLAYS):
        data = csv_rows(DOC/folder/"candidates.csv")
        for name in STRESS:
            samples = [r for r in data if r["method"]==name]
            count = {}
            for r in samples:
                count.setdefault(r["sample"],{})[r["candidate"]] = r["label"]==r["prediction"]
            check(len(count)==100,name)
            keys = list(next(iter(count.values())))
            check(all(list(v)==keys for v in count.values()),"inconsistent candidate list")
            for key in keys:
                values = [r for r in samples if r["candidate"]==key]
                only = sum(not scores[key] and all(v for k,v in scores.items() if k!=key)
                           for scores in count.values())
                rows.append(dict(cohort=cohort,method=name,candidate=key,n=len(values),
                                 correct=sum(r["label"]==r["prediction"] for r in values),unique_miss=only,
                                 selected=sum(int(r["selected"]) for r in values)))
    return rows


def main():
    data = collect()
    total,paired = summarize(data)
    for name,rows in (("whitebox_images",data),("whitebox_summary",total),
                      ("whitebox_paired",paired),("whitebox_candidates",candidate_stats())):
        write_rows(DOC/(name+".csv"),rows)
    inputs = [DOC/folder/f for folder in (*DIRECT,*REPLAYS) for f in ("protocol.json","pred.csv")]
    inputs += [DOC/folder/"candidates.csv" for folder in REPLAYS]
    inputs += [DOC/f for f in ("matched_static_images.csv","appearance_status.csv","template_margins.csv")]
    atomic_json(DOC/"whitebox_protocol.json",dict(code=file_hash(Path(__file__)),
        input={str(p.relative_to(DOC).as_posix()):file_hash(p) for p in inputs},methods=STRESS,
        statistics=dict(unit="chip",bootstrap=5000,paired="exact McNemar",multiple_adjustment=False)))
    for r in total:
        if r["cohort"]=="pooled":
            print(r["method"],*[r[k] for k in ("clean","margin4","screening","fresh_a","fresh_b","fresh_10","verified")])


if __name__=="__main__":
    main()
