"""Recount the main archived tables without a GPU, weights, NumPy or private data."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/aspect_discrimination/results"
ROUTES = ("clean","pgd","aa")
N = {"train":2334,"val":413,"test":2425,"vv":3569,"cv":2710,"dep30":1151}


def check(ok,detail):
    if not ok:
        raise ValueError(f"Archive mismatch: {detail}")


def read(key):
    with (DOC/(key+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def json_data(key):
    return json.loads((DOC/(key+".json")).read_text(encoding="utf-8-sig"))


def unique(items,fields):
    table = {}
    for r in items:
        k = tuple(r[f] for f in fields)
        check(k not in table,("duplicate",k))
        table[k] = r
    return table


def percentage(value,numerator,n):
    check(n>0 and abs(float(value)-numerator*100/n)<.00006,(value,numerator,n))


def labels():
    d = defaultdict(dict)
    for key in ("soc_angles","vv_angles","external_chips"):
        for r in read(key):
            split,sid,label = r["split"],r["sample"],r["label"]
            check(sid not in d[split] and 0<=int(label)<10,(split,sid))
            d[split][sid] = label
    check({k:len(v) for k,v in d.items()}==N,"split sizes")
    check(len(set().union(*d.values()))==sum(N.values()),"cross-split ID overlap")
    return d


def fixed(y):
    def load(key):
        tbl = unique((r for r in read(key) if r.get("stage","test")=="test"),("sample","route"))
        check(len(tbl)==len(y)*3,key)
        check(all(tbl[s,r]["label"]==label for s,label in y.items() for r in ROUTES),key+" labels")
        return tbl
    primary,extra,ref = [load(k) for k in ("pred_test","extra_pred","reference_pred")]
    def hits(table,name,route):
        routes = ROUTES if route=="joint" else [route]
        return [all(table[s,r][name]==y[s] for r in routes) for s in y]
    counts = Counter()
    for f in ("fixed","reference_fixed","extra_fixed"):
        for r in read(f):
            route,method = r["route"],r["method"]
            if (r["stage"]!="test" or route not in (*ROUTES,"joint")
                    or r.get("subset","all")!="all" or r.get("block","pooled")!="pooled"):
                continue
            if method=="ddim":
                variants = [(primary,"ddim")]
            elif f=="fixed":
                variants = [(primary,f"{method}_{i}") for i in range(8101,8104)]
            elif f=="reference_fixed":
                variants = [(ref,method)]
            else:
                variants = []
                for seed in range(8101,8111):
                    k = f"image_{method}_{seed}"
                    tbl = next(iter(extra.values()))
                    prefix = "extra_" if "extra_"+k in tbl else "replica_"
                    variants.append((primary,k) if k in next(iter(primary.values())) else (extra,prefix+k))
            numerator = sum(sum(hits(v,k,route)) for v,k in variants)
            check(int(r["n"])==len(y),(f,method))
            percentage(r["accuracy"],numerator,len(variants)*len(y))
            counts[f] += 1
    check(counts=={"fixed":68,"reference_fixed":28,"extra_fixed":32},counts)
    pairs = set()
    for r in read("extra_seeds"):
        if r["stage"]!="test" or r["subset"]!="all":
            continue
        def lookup(method):
            k = "image_"+method+"_"+r["seed"]
            if k in next(iter(primary.values())):
                return hits(primary,k,r["route"])
            pre = "extra_" if "extra_"+k in next(iter(extra.values())) else "replica_"
            return hits(extra,pre+k,r["route"])
        a,b = lookup(r["method"]),lookup(r["ref"])
        s = sum(i and not j for i,j in zip(a,b))
        h = sum(j and not i for i,j in zip(a,b))
        check((s,h,sum(a),sum(b))==tuple(int(r[k]) for k in ("saved","harmed","correct","ref_correct")),r)
        percentage(r["delta_pp"],s-h,len(y))
        pairs.add((r["method"],r["ref"],r["seed"],r["route"]))
    check(len(pairs)==6*10*4,len(pairs))
    print("Fixed SOC:",sum(counts.values()),"accuracies and",len(pairs),"per-seed comparisons")


def trajectory(y):
    data = unique(read("trajectory_images"),("sample","route"))
    check(len(data)==3*len(y),"trajectory count")
    for (sid,_),r in data.items():
        seq = r["trajectory"]
        check(r["label"]==y[sid] and len(seq)==20 and seq[-1]==r["final"],sid)
        check(int(r["times"])==seq.count(r["label"]) and bool(int(r["ever"]))==(r["label"] in seq),sid)
    for r in read("trajectory"):
        if r["subset"] not in ("all","BMP2","T72"):
            continue
        chosen = [s for s,k in y.items() if r["subset"]=="all" or {"BMP2":"1","T72":"7"}[r["subset"]]==k]
        n = sum(data[s,r["route"]]["trajectory"][int(r["step"])-1]==y[s] for s in chosen)
        check(n==int(r["correct"]) and len(chosen)==int(r["n"]),r)
    print("DDIM:",20*len(data),"trajectory decisions")


def continuations(y):
    cfg = json_data("tune_image_protocol")["config"]
    names = set(cfg["names"])
    training = unique(read("tune_image_training"),("method","batch"))
    check(len(training)==6*117 and len(names)==6,"continuation count")
    order = set()
    for m in names:
        batches = [training[m,str(i)] for i in range(117)]
        check(sum(int(u["n"]) for u in batches)==2334,m)
        check(all(0<float(z["grad"])<math.inf and 0<=float(z["linf"])<=8/255+2e-6 for z in batches),m)
        order.add(tuple(z["indices"] for z in batches))
    check(len(order)==1,"training samples differed")
    data = unique((r for r in read("tune_image_pred") if r["stage"]=="test"),("sample","route"))
    accuracy = unique((r for r in read("tune_image_fixed") if r["stage"]=="test" and r["subset"]=="all"),
                      ("method","route"))
    check(len(data)==3*len(y),"number of fixed continuation predictions")
    for m in names:
        for route in (*ROUTES,"joint"):
            choices = ROUTES if route=="joint" else [route]
            c = sum(all(data[s,k][m]==y[s] for k in choices) for s in y)
            r = accuracy[m.rsplit("_",1)[0],route]
            percentage(r["accuracy"],c,len(y))
    print("Continuation:",len(training),"batches and",len(names)*len(data),"test predictions")


def paired_results(y,first,second):
    rows = unique(read("whitebox_images"),("method","sample"))
    pairs = list(read("whitebox_paired"))
    summary = unique(read("whitebox_summary"),("cohort","method"))
    check(len(rows)==14*200 and len(summary)==3*14,"pooled result size")
    check(all(v["label"]==y[k[1]] and v["cohort"]==("primary" if k[1] in first else "confirm")
              for k,v in rows.items()),"pooled image labels")
    groups = {"primary":first,"confirm":second,"pooled":first+second}
    for (cohort,method),r in summary.items():
        ids = groups[cohort]
        check(int(r["n"])==len(ids),r)
        for key,value in r.items():
            if key in ("cohort","method","n") or value=="":
                continue
            check(int(value)==sum(int(rows[method,s][key]) for s in ids),(cohort,method,key))
    for r in pairs:
        ids = groups[r["cohort"]]
        diffs = Counter(int(rows[r["method"],s][r["route"]])-int(rows[r["ref"],s][r["ref_route"]]) for s in ids)
        a,b = diffs[1],diffs[-1]
        exact = min(1,2*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))
        check(float(r["saved"])==a and float(r["harmed"])==b and abs(exact-float(r["exact_p"]))<1e-8,r)
        percentage(r["delta_pp"],a-b,len(ids))
    direct = unique(read("static_ablation_images"),("method","sample","route"))
    check(len(direct)==4*2*200,"same-input outcome count")
    for r in read("static_ablation"):
        ids = groups[r["cohort"]]
        rr = [direct[r["method"],s,r["route"]] for s in ids]
        for v in rr:
            target = "margin4" if v["route"]=="direct" else "fresh_10"
            check(v["label"]==y[v["sample"]] and 0<=float(v["linf"])<=8/255+2e-6,v)
            check((v["label"]==v["with_ddim"])==int(rows[v["method"],v["sample"]][target]),v)
        for key in ("static","with_ddim"):
            check(sum(q[key]==q["label"] for q in rr)==int(r[key]),r)
    print("Both cohorts:",len(summary),"summaries,",len(pairs),"paired differences and",len(direct),"ablations")


def static(splits):
    status_names = {"appearance":("appearance_results","method","witness"),
                    "margin":("margin_verified","bank","witness"),"window":("window_final","method","counterexample")}
    total = 0
    for domain,(table,field,bad) in status_names.items():
        data = unique(read(domain+"_status"),("stage","sample"))
        check(len(data)==sum(N.values())-N["train"],domain)
        if domain=="window":
            for r in read("window_boundary"):
                old = data[r["stage"],r["sample"]]
                new = {"robust":"R","error":"E"}[r["outcome"]]
                check(old[r["method"]] in ("?",new),r)
                old[r["method"]] = new
        for (stage,sid),r in data.items():
            check(r["label"]==splits[stage][sid],sid)
        for r in read(table):
            if r["subset"]!="all":
                continue
            stage = r["stage"]
            k = r[field]+{"appearance":"","margin":"_"+r.get("radius",""),"window":"_"+r.get("training","")}[domain]
            counts = Counter(data[stage,sid][k] for sid in splits[stage])
            check(set(counts)<=set("REC") and int(r["open"])==0 and int(r["n"])==N[stage],r)
            for key,code in (("robust","R"),(bad,"E"),("clean_error","C")):
                check(int(r[key])==counts[code],r)
            percentage(r["lower"],counts["R"],N[stage])
            percentage(r["upper"],counts["R"],N[stage])
            percentage(r["clean"],N[stage]-counts["C"],N[stage])
            total += N[stage]
    closed = {(r["stage"],r["bank"],r["sample"]) for r in read("box_boundary") if r["both_strict"]=="True"}
    status = {}
    for r in read("box_images"):
        k = r["stage"],r["bank"],r["sample"]
        check(k not in status and r["label"]==splits[k[0]][k[2]],k)
        status[k] = "robust" if k in closed else r["status"]
    for r in read("box_final"):
        if r["subset"]=="all":
            stage = r["stage"]
            c = Counter(status[stage,r["bank"],s] for s in splits[stage])
            check(all(c[k]==int(r[k]) for k in ("robust","open","error","clean_error")),r)
            percentage(r["lower"],c["robust"],N[stage])
    print("Static:",total,"appearance, training and window outcomes plus",len(status),"box cases")
    return status


def adaptive(key,ids,y,static_status,envelope,n_methods):
    protocol = json_data(key+"/protocol")
    meta = protocol["config"]
    check(meta["ids"]==ids and len(ids)==len(set(ids)),key+" cohort")
    check(Counter(y[i] for i in ids)==Counter({str(i):len(ids)//10 for i in range(10)}),key+" class weights")
    table = unique(read(key+"/pred"),("method","sample"))
    models = unique(read(key+"/summary"),("method",))
    check(len(models)==n_methods and len(table)==n_methods*len(ids),key+" size")
    check(set(protocol["hashes"])=={k[0] for k in models},key+" weights")
    hits = {}
    for (method,),r in models.items():
        sub = [table[method,s] for s in ids]
        check(int(r["n"])==len(sub),method)
        for s,v in zip(ids,sub):
            check(v["label"]==y[s] and math.isfinite(float(v["grad"])) and float(v["grad"])>0
                  and 0<=float(v["linf"])<=8/255+2e-6,(method,s))
            if method=="fusion_angle" and envelope["test",s]["protected"]=="1":
                check(all(v[k]==y[s] for k in (*ROUTES,"adaptive")),s)
        h = {k:[v[k]==v["label"] for v in sub] for k in (*ROUTES,"adaptive")}
        h["fixed_joint"] = list(map(all,zip(*(h[k] for k in ROUTES))))
        h["all_joint"] = [u and v for u,v in zip(h["fixed_joint"],h["adaptive"])]
        check(all(sum(v)==int(r[k]) for k,v in h.items()),(key,method))
        hits[method] = h
    for r in read(key+"/paired"):
        a,b = (hits[r[k]][r["route"]] for k in ("method","ref"))
        saved,harmed = (sum(u and not v for u,v in zip(x,z)) for x,z in ((a,b),(b,a)))
        check(float(r["saved"])==saved and float(r["harmed"])==harmed and int(r["n"])==len(ids),r)
        percentage(r["delta_pp"],saved-harmed,len(ids))
    print(key,len(ids),"x",len(models),"checked. Static robust",sum(static_status["test","angle",s]=="robust" for s in ids))
    return table


def replay(key,ids,y,static_status,envelope):
    p = unique(read(key+"/pred"),("method","sample"))
    expected = json_data(key+"/protocol")
    check(expected["config"]["ids"]==ids and len(p)==len(ids)*len(expected["methods"]),key)
    choices = defaultdict(list)
    for r in read(key+"/candidates"):
        check(r["label"]==y[r["sample"]],r)
        choices[r["method"],r["sample"]].append(r)
    for r in read(key+"/summary"):
        name = r["method"]
        items = [p[name,s] for s in ids]
        for sid,v in zip(ids,items):
            pool = choices[name,sid]
            selected, = [q for q in pool if int(q["selected"])]
            check([u["candidate"] for u in pool]==expected["methods"][name]["candidates"],v)
            check(selected["candidate"]==v["selected"] and selected["prediction"]==v["screening"],v)
            check((v["screening"]==y[sid])==all(x["prediction"]==y[sid] for x in pool),v)
            check(int(v["static_robust"])==(static_status["test","angle",sid]=="robust"),v)
            if name=="fusion_angle":
                if int(envelope["test",sid]["protected"]):
                    check(all(v[k]==y[sid] for k in ("screening","fresh_a","fresh_b","fresh_10")),v)
                if int(envelope["test",sid]["forced_error"]):
                    check(next(q["prediction"] for q in pool if q["candidate"]=="envelope")!=y[sid],v)
        for k in ("screening","fresh_a","fresh_b","fresh_10"):
            check(sum(v[k]==v["label"] for v in items)==int(r[k]),r)
    print(key,len(p),"fresh decisions checked")


def run(fixed_only):
    d = labels()
    y = d["test"]
    fixed(y)
    trajectory(y)
    continuations(y)
    states = static(d)
    env = unique(read("fusion_cases"),("stage","sample"))
    for r in read("fusion_interval"):
        if r["subset"]!="all":
            continue
        stage = r["stage"]
        for k in ("protected","forced_error"):
            check(int(r[k])==sum(int(env[stage,s][k]) for s in d[stage]),r)
    if fixed_only:
        return
    main = "adaptive_ce_eot2_n100_b20"
    ids = json_data(main+"/protocol")["config"]["ids"]
    second = json_data("confirm_ids")["ids"]
    check(not set(ids)&set(second) and len(ids)==len(second)==100,"paired cohorts")
    first = adaptive(main,ids,y,states,env,27)
    for name,sample,methods in (("adaptive_margin_eot4_n100_b20",ids,11),("adaptive_ce_eot4_n40_b20",ids[:40],3)):
        other = adaptive(name,sample,y,states,env,methods)
        for k,v in other.items():
            check(all(v[route]==first[k][route] for route in ROUTES),("fixed replay",k))
    confirm = "confirm_margin_eot4_n100_b20"
    check(not set(json_data(confirm+"/protocol")["config"]["excluded"])&set(ids+second),"old cohorts")
    adaptive(confirm,second,y,states,env,11)
    replay("replay_primary",ids,y,states,env)
    replay("replay_confirm",second,y,states,env)
    paired_results(y,ids,second)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed-only",action="store_true")
    run(p.parse_args().fixed_only)
