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


def paired_counts(r,a,b):
    """Check the effect size and exact paired test using only per-chip outcomes."""
    check(len(a)==len(b)==int(r["n"])>0,r)
    wins = sum(u and not v for u,v in zip(a,b))
    losses = sum(v and not u for u,v in zip(a,b))
    n = wins+losses
    p = min(1,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    check(float(r["saved"])==wins and float(r["harmed"])==losses
          and int(r["discordant"])==n and abs(p-float(r["exact_p"]))<1e-8,r)
    percentage(r["delta_pp"],wins-losses,len(a))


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


def paired_results(y,first,second,predictions,fresh):
    rows = unique(read("whitebox_images"),("method","sample"))
    pairs = list(read("whitebox_paired"))
    summary = unique(read("whitebox_summary"),("cohort","method"))
    check(len(rows)==14*200 and len(summary)==3*14,"pooled result size")
    check(all(v["label"]==y[k[1]] and v["cohort"]==("primary" if k[1] in first else "confirm")
              for k,v in rows.items()),"pooled image labels")
    groups = {"primary":first,"confirm":second,"pooled":first+second}
    static_inputs = unique((r for r in read("matched_static_images") if r["loss"]=="margin"),("bank","sample"))
    states = unique((r for r in read("appearance_status") if r["stage"]=="test"),("sample",))
    for (method,sid),r in rows.items():
        if method.startswith("static_"):
            bank = method.removeprefix("static_")
            direct = static_inputs[bank,sid]
            status = states[(sid,)][bank]
            check(int(r["verified"])==(status=="R")==int(direct["robust"])
                  and int(r["margin4"])==(direct["pred"]==y[sid])
                  and int(r["clean"])==(status!="C")==int(direct["clean"]),r)
        else:
            d,f = predictions[method,sid],fresh[method,sid]
            flags = {k:d[k]==y[sid] for k in ROUTES}
            flags.update(margin4=d["adaptive"]==y[sid])
            flags.update({k:f[k]==y[sid] for k in ("screening","fresh_a","fresh_b","fresh_10")})
            for q,k in (("fresh_joint","fresh_10"),("direct_joint","margin4")):
                flags[q] = flags[k] and all(flags[v] for v in ROUTES)
            flags["both_fresh"] = flags["fresh_a"] and flags["fresh_b"]
            check(r["verified"]=="" and all(int(r[k])==v for k,v in flags.items()),r)
    for (cohort,method),r in summary.items():
        ids = groups[cohort]
        check(int(r["n"])==len(ids),r)
        for key,value in r.items():
            if key in ("cohort","method","n") or value=="":
                continue
            check(int(value)==sum(int(rows[method,s][key]) for s in ids),(cohort,method,key))
    for r in pairs:
        ids = groups[r["cohort"]]
        paired_counts(r,[int(rows[r["method"],s][r["route"]]) for s in ids],
                      [int(rows[r["ref"],s][r["ref_route"]]) for s in ids])
    direct = unique(read("static_ablation_images"),("method","sample","route"))
    ablations = unique(read("static_ablation"),("method","route","cohort"))
    check(len(direct)==4*2*200 and len(ablations)==24,"same-input outcome count")
    for r in ablations.values():
        ids = groups[r["cohort"]]
        rr = [direct[r["method"],s,r["route"]] for s in ids]
        for v in rr:
            target = "margin4" if v["route"]=="direct" else "fresh_10"
            check(v["label"]==y[v["sample"]] and 0<=float(v["linf"])<=8/255+2e-6,v)
            k = (v["method"],v["sample"])
            source = predictions[k]["adaptive"] if target=="margin4" else fresh[k]["fresh_10"]
            candidate = "own_margin" if target=="margin4" else fresh[k]["selected"]
            check(v["with_ddim"]==source and v["candidate"]==candidate and v["cohort"]==rows[k]["cohort"],v)
            status = states[(k[1],)][v["method"].split("_",1)[1]]
            check((status=="R")==int(v["verified"]) and (status!="R" or v["static"]==v["label"]),v)
        for key in ("static","with_ddim"):
            check(sum(q[key]==q["label"] for q in rr)==int(r[key]),r)
        paired_counts(r,[q["with_ddim"]==q["label"] for q in rr],[q["static"]==q["label"] for q in rr])
        status = Counter((int(q["verified"]),q["static"]==q["label"],q["with_ddim"]==q["label"]) for q in rr)
        check(int(r["lost_verified"])==status[1,True,False] and int(r["verified"])==sum(int(q["verified"]) for q in rr)
              and int(r["both_correct_unverified"])==status[0,True,True]
              and int(r["lost_unverified"])==status[0,True,False],r)
    print("Both cohorts:",len(summary),"summaries,",len(pairs),"paired differences and",len(direct),"ablations")


def matched_inputs(y,ids,second,direct):
    p = unique(read("matched_inputs_images"),("input","sample"))
    scores = unique(read("matched_inputs"),("cohort","input","method"))
    cfg = json_data("matched_inputs_protocol")
    cohorts = {"primary":ids,"confirm":second,"pooled":ids+second}
    methods = set(cfg["runs"][0]["models"])
    sources = set(ROUTES)|methods
    check(len(methods)==5 and len(sources)==8 and len(p)==1600 and len(scores)==120,"matched input size")
    n = 0
    for run,key in zip(cfg["runs"],("adaptive_margin_eot4_n100_b20","confirm_margin_eot4_n100_b20"),strict=True):
        meta = json_data(key+"/protocol")
        check(run["ids"]==meta["config"]["ids"] and run["decision"]==meta["config"]["decision"]
              and run["repeats"]==5 and run["batch"]==20 and set(run["inputs"])==sources
              and run["models"]=={k:meta["hashes"][k] for k in methods},key)
        for sid in run["ids"]:
            for source in sources:
                r = p[source,sid]
                check(r["label"]==y[sid] and r["cohort"]==run["cohort"],r)
                for m in methods:
                    gap = float(r[m+"_gap"])
                    check(0<=int(r[m])<10 and math.isfinite(gap) and
                          (gap==0 or (gap>0)==(r[m]==y[sid])),r)
                    if m.startswith("image_"):
                        check(0<=float(r[m+"_rms"])<=8.0001,r)
                    if source in ROUTES or m==source:
                        check(r[m]==direct[m,sid][source if source in ROUTES else "adaptive"],r)
                        n += 1
    check(n==cfg["reproduced"]==4000,"fixed and direct decision count")
    for (group,source,m),r in scores.items():
        samples = [p[source,sid] for sid in cohorts[group]]
        v,w = ([q[k]==q["label"] for q in samples] for k in (m,"ddim"))
        paired_counts(r,v,w)
        improved = sum(not hit and float(q[m+"_gap"])>float(q["ddim_gap"]) for hit,q in zip(w,samples))
        check(int(r["correct"])==sum(v) and int(r["ddim"])==sum(w) and int(r["wrong_before"])==len(w)-sum(w)
              and int(r["gap_improved_on_wrong"])==improved,r)
        if r["edit_rms"]:
            check(abs(float(r["edit_rms"])-sum(float(q[m+"_rms"]) for q in samples)/len(w))<1e-7,r)
    near = "image_near_8101"
    groups = defaultdict(list)
    for sid in ids+second:
        groups[tuple(p[k,sid][near]==y[sid] for k in ("pgd",near))].append(sid)
    gallery = unique(read("matched_input_examples"),("sample","route"))
    check(len(gallery)==len(groups)*2,"gallery size")
    for pair,group in groups.items():
        sid = sorted(group)[len(group)//2]
        for k in ("pgd",near):
            r,s = gallery[sid,k],p[k,sid]
            check((int(r["fixed_hit"]),int(r["direct_hit"]))==pair and int(r["group_n"])==len(group)
                  and r["near"]==s[near] and r["ddim"]==s["ddim"] and r["label"]==y[sid],r)
    print("Matched inputs:",len(p)*len(methods),"predictions,",n,"original decisions reproduced")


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
    classes = unique(read(key+"/by_class"),("method","subset"))
    labels = {s.split("/")[1] for s in ids}
    check(len(labels)==10 and len(classes)==10*n_methods,key+" classes")
    check(len(models)==n_methods and len(table)==n_methods*len(ids),key+" size")
    check(set(protocol["hashes"])=={k[0] for k in models},key+" weights")
    hits = {}
    for (method,),r in models.items():
        sub = [table[method,s] for s in ids]
        check(int(r["n"])==len(sub),method)
        for s,v in zip(ids,sub):
            check(v["label"]==y[s] and math.isfinite(float(v["grad"])) and float(v["grad"])>0
                  and 0<=float(v["linf"])<=8/255+2e-6
                  and all(0<=int(v[k])<10 for k in (*ROUTES,"adaptive")),(method,s))
            if method=="fusion_angle" and envelope["test",s]["protected"]=="1":
                check(all(v[k]==y[s] for k in (*ROUTES,"adaptive")),s)
        h = {k:[v[k]==v["label"] for v in sub] for k in (*ROUTES,"adaptive")}
        h["fixed_joint"] = list(map(all,zip(*(h[k] for k in ROUTES))))
        h["all_joint"] = [u and v for u,v in zip(h["fixed_joint"],h["adaptive"])]
        check(all(sum(v)==int(r[k]) for k,v in h.items()),(key,method))
        for cls in labels:
            stats = classes[method,cls]
            indices = [i for i,s in enumerate(ids) if s.split("/")[1]==cls]
            check(int(stats["n"])==len(indices) and
                  all(sum(v[i] for i in indices)==int(stats[k]) for k,v in h.items()),stats)
        hits[method] = h
    pairs = unique(read(key+"/paired"),("method","ref","route"))
    check(len(pairs)==n_methods*(n_methods-1)*6,key+" paired count")
    for r in pairs.values():
        a,b = (hits[r[k]][r["route"]] for k in ("method","ref"))
        paired_counts(r,a,b)
    print(key,len(ids),"x",len(models),"checked. Static robust",sum(static_status["test","angle",s]=="robust" for s in ids))
    return table


def sensitivity(ids,direct):
    keys = ("ce2","ce4","margin4")
    rows = unique(read("eot_sensitivity_pred"),("method","sample"))
    totals = unique(read("eot_sensitivity_summary"),("method",))
    pairs = unique(read("eot_sensitivity_paired"),("method","condition","ref"))
    check(len(rows)==3*len(ids) and len(totals)==3 and len(pairs)==9
          and ids==json_data("eot_sensitivity_protocol")["ids"],"EOT comparison")
    for (method,),r in totals.items():
        hits = {}
        for k,source in zip(keys,direct):
            observed = [rows[method,s] for s in ids]
            check(all(v[k]==source[method,s]["adaptive"] and v["label"]==source[method,s]["label"]
                      for s,v in zip(ids,observed)),(k,method))
            hits[k] = [v[k]==v["label"] for v in observed]
            check(int(r["n"])==len(ids) and sum(hits[k])==int(r[k]),r)
        check(sum(map(all,zip(*hits.values())))==int(r["joint"]),r)
        for a,b in (("ce4","ce2"),("margin4","ce4"),("margin4","ce2")):
            paired_counts(pairs[method,a,b],hits[a],hits[b])
    print("EOT sensitivity:",len(rows),"matched image comparisons")


def replay(key,ids,y,static_status,envelope,direct):
    p = unique(read(key+"/pred"),("method","sample"))
    expected = json_data(key+"/protocol")
    cfg = expected["config"]
    check(cfg["ids"]==ids and len(p)==len(ids)*len(expected["methods"]) and cfg["repeats"]==5
          and len(set(cfg["seeds"]))==3 and cfg["batch"]==20,key)
    check(direct["config"]["source"]==cfg["source"] and set(direct["hashes"])==set(expected["methods"]),key)
    seeds = [*cfg["seeds"],*(direct["config"][k] for k in ("search","check","decision"))]
    check(len({s+i for s in seeds for i in range(0,len(ids),20)})==len(seeds)*len(ids)//20,key+" seeds")
    choices = defaultdict(list)
    for r in read(key+"/candidates"):
        check(r["label"]==y[r["sample"]] and 0<=int(r["prediction"])<10 and r["selected"] in ("0","1"),r)
        choices[r["method"],r["sample"]].append(r)
    totals = unique(read(key+"/summary"),("method",))
    check(set(choices)==set(p) and {m[0] for m in totals}==set(expected["methods"]),key)
    routes = ("screening","fresh_a","fresh_b","fresh_10")
    hits = {}
    for r in totals.values():
        name = r["method"]
        meta = expected["methods"][name]
        check(meta["model"]==direct["hashes"][name] and int(r["n"])==len(ids) and int(r["replay_checked"])==20
              and int(r["candidates"])==len(meta["candidates"])==len(meta["inputs"])
              and set(meta["candidates"])==set(meta["inputs"]),r)
        items = [p[name,s] for s in ids]
        for sid,v in zip(ids,items):
            pool = choices[name,sid]
            selected, = [q for q in pool if int(q["selected"])]
            check(v["label"]==y[sid] and all(0<=int(v[k])<10 for k in routes)
                  and math.isfinite(float(v["selected_gap"])),v)
            check([u["candidate"] for u in pool]==expected["methods"][name]["candidates"],v)
            check(selected["candidate"]==v["selected"] and selected["prediction"]==v["screening"],v)
            check((v["screening"]==y[sid])==all(x["prediction"]==y[sid] for x in pool),v)
            check(int(v["static_robust"])==(static_status["test","angle",sid]=="robust"),v)
            if name=="fusion_angle":
                if int(envelope["test",sid]["protected"]):
                    check(all(v[k]==y[sid] for k in ("screening","fresh_a","fresh_b","fresh_10")),v)
                if int(envelope["test",sid]["forced_error"]):
                    check(next(q["prediction"] for q in pool if q["candidate"]=="envelope")!=y[sid],v)
        for k in routes:
            hits[name,k] = [v[k]==v["label"] for v in items]
            check(sum(hits[name,k])==int(r[k]),r)
        check(sum(a!=b for a,b in zip(hits[name,"fresh_a"],hits[name,"fresh_b"]))==int(r["differing_hits"]),r)
    static = [static_status["test","angle",s]=="robust" for s in ids]
    for r in read(key+"/paired"):
        ref = static if r["ref"]=="static_angle" else hits[r["ref"],r["route"]]
        paired_counts(r,hits[r["method"],r["route"]],ref)
    print(key,len(p),"fresh decisions checked")
    return p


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
    margin = "adaptive_margin_eot4_n100_b20"
    nested = "adaptive_ce_eot4_n40_b20"
    direct = {}
    for name,sample,methods in ((margin,ids,11),(nested,ids[:40],3)):
        other = adaptive(name,sample,y,states,env,methods)
        direct[name] = other
        for k,v in other.items():
            check(all(v[route]==first[k][route] for route in ROUTES),("fixed replay",k))
    sensitivity(ids[:40],(first,direct[nested],direct[margin]))
    confirm = "confirm_margin_eot4_n100_b20"
    a,b = (json_data(k+"/protocol") for k in (margin,confirm))
    excluded = set(b["config"]["excluded"])
    check(len(excluded)==400 and not excluded.intersection(ids+second),"old cohorts")
    check(a["hashes"]==b["hashes"] and all(a["config"][k]==b["config"][k]
          for k in ("source","repeats","batch","config")),"two-cohort settings")
    direct[confirm] = adaptive(confirm,second,y,states,env,11)
    expanded = replay("replay_primary",ids,y,states,env,a)
    core = replay("replay_primary_common",ids,y,states,env,a)
    follow = replay("replay_confirm",second,y,states,env,b)
    full,common,other = (json_data(k+"/protocol") for k in ("replay_primary","replay_primary_common","replay_confirm"))
    check(full["config"]==common["config"],"first-cohort replay seeds")
    for name,meta in common["methods"].items():
        extra = full["methods"][name]
        check(meta["candidates"]==other["methods"][name]["candidates"]==
              [v for v in extra["candidates"] if v!="own_ce"] and "own_ce" in extra["candidates"]
              and all(meta["inputs"][k]==extra["inputs"][k] for k in meta["candidates"]),name)
    for k,v in expanded.items():
        if v["selected"]!="own_ce":
            check(v==core[k],("CE-free selection",k))
    paired_results(y,ids,second,direct[margin]|direct[confirm],core|follow)
    matched_inputs(y,ids,second,direct[margin]|direct[confirm])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed-only",action="store_true")
    run(p.parse_args().fixed_only)
