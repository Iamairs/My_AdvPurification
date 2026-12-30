"""Paired intersections and label geometry. No model access and no learning on test labels."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json, json_hash
from ..resources import read_json
from . import analysis as a, engine as e, probes as pr, protocol as p

STAGES = ("raw","blur1","blur2","noise100","wiener","matched100","weak","train_zero","first",
          "ddim01","ddim10","ddim20","shared_guided","direct75_120","direct75_20","local","joint")
FAMILIES = {"linf":p.ATTACKS[:3],"l2":p.ATTACKS[3:],"all":p.ATTACKS}


def intersect(chips):
    """Rows are reader-specific views of each ID. Count IDs, not a product of accuracies."""
    if chips.ndim != 3 or chips.dtype != torch.bool or not all(chips.shape):
        raise ValueError("Need reader x view x sample binary decisions")
    all_attacks = chips.all(1)
    return dict(n=chips.size(-1),readers=chips.size(0),attacks=chips.size(1),
                all_per_reader=100*a.mean(all_attacks),all_joint=int(all_attacks.all(0).sum()),
                mean=100*a.mean(chips),none_joint=int((~chips).all(1).all(0).sum()),
                **{key:int(obs.sum()) for key,obs in zip(p.READERS,all_attacks,strict=True)})


def by_id(predictions,y):
    for stage in STAGES:
        for head in ("probe","original"):
            for family,attacks in FAMILIES.items():
                hit=torch.stack([torch.stack([pr.decode(predictions[k+"/"+attack][stage][head])==y
                                  for attack in attacks]) for k in p.READERS])
                clean=torch.stack([pr.decode(predictions[k+"/clean"][stage][head])==y for k in p.READERS])
                groups=intersect(hit)
                yield dict(stage=stage,head=head,family=family,**groups,
                           joint_with_clean=int((hit.all(1)&clean).all(0).sum()))


def signal(rows):
    """Report absolute scale relative to raw as well as alignment relative to each treatment."""
    base={v["source"]:float(v["clean_signal"]) for v in rows if v["stage"]=="raw"
          and v["left"]=="clean" and v["right"]=="clean"}
    if set(base)!=set(p.READERS) or min(base.values())<=0:
        raise ValueError("Missing untreated anchors")
    for row in rows:
        if row["left"]!="clean" or row["right"]=="clean":
            continue
        u,v,w=(float(row[k]) for k in ("clean_signal","right_signal","alignment"))
        raw=base[row["source"]]
        yield dict(source=row["source"],stage=row["stage"],attack=row["right"],
                   clean_relative_to_raw=u/raw,attacked_relative_to_raw=v/raw,
                   cross_relative_to_raw=w/raw,within_attacked=v/u,clean_attacked=w/u,
                   difference=(u+v-2*w)/u)


def guidance(predictions,y):
    """Condition on the two initial decisions. A correct target need not translate into a correct image."""
    for name,base in (("shared_guided","ddim20"),("direct75_120_guided","direct75_120"),
                      ("direct75_20_guided","direct75_20")):
        for route,data in predictions.items():
            if name not in data:
                continue
            source,attack=route.split("/")
            a0=pr.decode(data[base]["original"])
            t=pr.decode(data[name]["target"])
            b=pr.decode(data[name]["original"])
            before,target,after=a0==y,t==y,b==y
            eligible=(~before)&target
            risk=before&(~target)
            lost=before&(~after)
            yield dict(source=source,attack=attack,method=name,n=len(y),
                       original=int(before.sum()),reference=int(target.sum()),correct=int(after.sum()),
                       agree=int((t==b).sum()),gained=int((~before&after).sum()),lost=int(lost.sum()),
                       lost_to_target=int((lost&(t==b)).sum()),correct_target_only=int(eligible.sum()),
                       corrected=int((eligible&after).sum()),correct_image_only=int(risk.sum()),
                       changed_to_wrong=int((risk&~after).sum()))


def projection_check(study,rows):
    primary={(r["source"],r["attack"]):r for r in rows if r["stage"]=="train_zero"}
    for pair in a.groups():
        source,attack=pair
        item=study.items["first"][pair]
        out=item["extra"]["response"]
        nonzero=out["nonzero"]
        stable=out["input_length"]>.001
        tiny=nonzero & ~stable
        good=study.hit(a.CLEAN,"raw",source,"original")
        main=out["train_zero_pre_gain"]
        alternate=primary[pair]
        if int(stable.sum())!=int(alternate["stable_n"]):
            raise ValueError("Changed small-denominator mask")
        yield dict(source=source,attack=attack,n=len(main),nonzero=int(nonzero.sum()),
                   near_zero=int(tiny.sum()),near_zero_clean_wrong=int((tiny&~good).sum()),
                   min_nonzero=float(out["input_length"][nonzero].min()),stable_n=int(stable.sum()),
                   analytic=a.mean(main[nonzero]),direct=float(alternate["gain"]),
                   stable_analytic=a.mean(main[stable]),stable_direct=float(alternate["stable_gain"]),
                   stable_strong_negative=int((stable & (out["first_pre_gain"]<0)).sum()))


def interaction(study,obs):
    """Per-chip difference of differences in percentage points. Same fitted heads as main run."""
    for q,tags in obs["settings"]["factor"].items():
        results=read_json(p.TABLES/"supplement_predictions.json")
        rows={}
        for route in a.groups():
            record=results["/".join(route)]["read"]
            u,v,w,x=[(pr.decode(record[k])==study.labels).double()*100 for k in tags]
            rows[route]=dict(matched=u,coefficient=v,condition=w,both=x,
                             coefficient_when_matched=v-u,coefficient_when_high=x-w,
                             condition_when_matched=w-u,condition_when_high=x-v,
                             interaction=(x-w)-(v-u))
        for family,attacks in FAMILIES.items():
            for key in ("all",*p.READERS):
                selected=[rec for (src,attack),rec in rows.items() if attack in attacks and key in ("all",src)]
                for name in selected[0]:
                    values=torch.stack([item[name] for item in selected]).mean(0)
                    stat=a.audit.interval(values.numpy(),study.draws)
                    yield dict(actual=int(q),source=key,family=family,term=name,routes=len(selected),
                               n=len(values),value=stat["delta"],low=stat["low"],high=stat["high"])


def run(cfg):
    study=a.Study(cfg)
    predictions=read_json(p.TABLES/"predictions.json")
    ext=read_json(p.TABLES/"supplement.json")
    if (ext["stamp"]["protocol"]!=json_hash(study.ids) or
            json_hash(predictions)!=read_json(p.TABLES/"evaluation.json")["predictions"]):
        raise ValueError("Changed scored inputs")
    tables={"all_attacks":list(by_id(predictions,study.labels)),
            "signal":list(signal(a.read("alignment"))),
            "guidance":list(guidance(predictions,study.labels)),
            "small_differences":list(projection_check(study,a.read("noise_levels"))),
            "factorial":list(interaction(study,ext["stamp"]))}
    report=dict(sample=json_hash(study.ids),code=e.code(__file__),post_hoc=True,
                tables={k:a.save(k,v) for k,v in tables.items()})
    atomic_json(p.TABLES/"consistency.json",report)
    print("checked all-view intersections and factorial effects", {k:len(v) for k,v in tables.items()})
