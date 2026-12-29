"""Additional denominators, native-vs-transformed margins, and checks that do not train a model."""
from __future__ import annotations

import math

import numpy as np
import torch

from .....common.artifacts import atomic_json, json_hash
from .....common.data import make_dataset
from ..spatial import summary as spatial
from . import analysis as a, engine as e, protocol as p

EARLY=("raw","noise100","matched100","weak","train_zero","first","ddim01")
TRAJECTORY=("ddim01","ddim10","ddim20")


def overlap(cfg,study):
    """Archived identifiers describe acquisition instances, not independent new vehicles."""
    train=make_dataset(cfg,"train",full=True)
    test=make_dataset(cfg,"test",full=True)
    ids=set(study.ids["ids"])
    selected=[row for row in test.records if row["output"] in ids]
    if (len(selected)!=len(ids) or any(not k["target_serial"] for k in selected)
            or set(v["png_sha256"] for v in train.records)&set(v["png_sha256"] for v in selected)):
        raise ValueError("Training/evaluation pairing failure")
    for label in study.ids["classes"]:
        original=[r for r in train.records if r["class"]==label]
        chosen=[r for r in selected if r["class"]==label]
        vehicles={r["target_serial"] for r in original}
        unseen=[r for r in chosen if r["target_serial"] not in vehicles]
        if len(chosen)!=20 or not original:
            raise ValueError("Bad class counts")
        yield dict(label=label,train=len(original),sample=len(chosen),train_serials=len(vehicles),
                   sample_serials=len({r["target_serial"] for r in chosen}),unseen=len(unseen),
                   disjoint_paths=len({r["output"] for r in chosen}-{r["output"] for r in original}))


def mcnemar(first_only,second_only):
    """Exact two-sided sign test of the conditional discordant-pair probability."""
    total=first_only+second_only
    if first_only<0 or second_only<0:
        raise ValueError("Expected nonnegative counts")
    tail=sum(math.comb(total,k) for k in range(min(first_only,second_only)+1))
    return min(1.,2*tail/2**total)


def sensitivity(study):
    for route in a.groups():
        key,attack=route
        info=study.items["first"][route]["extra"]
        clean=study.hit(a.CLEAN,"raw",key,"original")
        original=study.hit(route,"raw",head="original")
        fixed=clean&~original
        ok=~info["mismatch"]
        eligible=info["response"]["nonzero"]
        baseline=study.hit(route,"raw")
        first=study.hit(route,"first")
        common=study.hit(a.CLEAN,"raw",key)&study.hit(a.CLEAN,"first",key)
        subsets={"full":torch.ones_like(clean),"archive_match":ok,"nonzero":eligible,
                 "original_failure":fixed,"confirmed_failure":fixed & ok & eligible,
                 "both_clean_probes":common}
        for name,mask in subsets.items():
            if not mask.any():
                raise ValueError("Empty diagnostic group")
            pair=a.paired(baseline[mask],first[mask])
            yield dict(source=key,attack=attack,subset=name,n=int(mask.sum()),**pair,
                       **{tag:int(study.hit(route,tag)[mask].sum()) for tag in EARLY},
                       p_exact=mcnemar(pair["first_only"],pair["second_only"]))


def per_class(study):
    for i,name in enumerate(study.ids["classes"]):
        group=study.labels==i
        for family,attacks in (("linf",p.ATTACKS[:3]),("l2",p.ATTACKS[3:]),("all",p.ATTACKS)):
            routes=[k for k in a.groups() if k[1] in attacks]
            base={t:torch.stack([study.hit(k,t) for k in routes]).double().mean(0) for t in EARLY}
            change=base["first"]-base["raw"]
            yield dict(label=name,family=family,n=int(group.sum()),routes=len(routes),
                       **{k:100*a.mean(v[group]) for k,v in base.items()},
                       delta=100*a.mean(change[group]),without_this_class=100*a.mean(change[~group]))


def margin_parts(study):
    """Use a single, pre-defined subset per route. The identity is exact for multiclass logits."""
    for route in a.groups():
        key,attack=route
        for analysis,stages in (("early",EARLY),("trajectory",TRAJECTORY),("tradeoff",("raw","weak","train_zero","first"))):
            store={}
            for stage in stages:
                phase="shared" if stage in TRAJECTORY else "first"
                store[stage]=a.entries(study.items[phase][route],stage,key)["geom"]
            same=torch.stack([item["ok"] for item in store.values()]).all(0)
            for stage,item in store.items():
                gaps=item["gap"][same]
                geom=item["pressure"][same]
                if not torch.equal(geom>=1,gaps<=0):
                    raise ValueError("Incorrect margin crossing")
                yield dict(source=key,attack=attack,comparison=analysis,stage=stage,n=int(same.sum()),
                           crossed=int((gaps<=0).sum()),pressure=a.median(geom),
                           gap_before=a.median(item["clean_gap"][same]),gap_after=a.median(gaps),
                           q90=float(geom.quantile(.9)))


def image_tensor(row):
    return {**{k:v["pred"]["original"].long() for k,v in row["readers"].items()},**row["metrics"]}


def confirm_images(study):
    """Recount the four simultaneous inequalities through the prior spatial-pilot implementation."""
    expected={(row["source"],row["attack"],row["stage"]):row for row in a.image_quality(study,a.ALL)}
    normal=image_tensor(study.items["first"][a.CLEAN]["stages"]["raw"])
    for route in a.groups():
        key,attack=route
        old=image_tensor(study.items["first"][route]["stages"]["raw"])
        for phase in a.ALL:
            for stage,row in study.items[phase][route]["stages"].items():
                indicators=spatial.masks(image_tensor(row),old,normal,key,study.labels)
                record=expected[key,attack,a.view(stage)]
                for tag in ("eligible","strict","all_strict","recovered","improved","all_correct"):
                    if record[tag]!=int(indicators[tag].sum()):
                        raise ValueError(f"Image eligibility changed in {key}/{attack}/{stage}/{tag}")
    return len(expected)


def macro(study):
    raw={(r["source"],r["attack"],r["stage"]):r for r in a.readouts(study,a.ALL) if r["reader"]==r["source"]}
    values=list(a.image_quality(study,a.ALL))
    readers_without_mobile=(p.READERS[0],*p.READERS[2:])
    for cohort,readers in (("available",p.READERS),("common_three",readers_without_mobile)):
        for group,attacks in (("all",p.ATTACKS),("linf",p.ATTACKS[:3]),("l2",p.ATTACKS[3:])):
            for stage in dict.fromkeys(row["stage"] for row in values):
                subset=[r for r in values if r["stage"]==stage and r["source"] in readers and r["attack"] in attacks]
                if not subset:
                    continue
                probes=[raw[r["source"],r["attack"],stage] for r in subset]
                count=sum(r["n"] for r in subset)
                def pct(name,rows=subset):
                    return sum(v[name] for v in rows)*100/count
                yield dict(cohort=cohort,group=group,stage=stage,routes=len(subset),n_ids=len(study.labels),
                           n_decisions=count,original=pct("correct"),original_clean=pct("clean"),
                           clean_loss=pct("lost_clean"),probe=pct("probe",probes),probe_clean=pct("probe_clean",probes),
                           other=100*float(np.mean([r["others_correct"] for r in subset])),
                           target=pct("reference") if all(r["reference"]!="" for r in subset) else "",
                           **{k:sum(r[k] for r in subset) for k in ("eligible","recovered","improved","strict","all_strict",
                                                                  "all_correct","better_rmse","better_ssim")},
                           **{k:float(np.mean([r[k] for r in subset])) for k in (*a.QUALITY,"change")})


def transfer(study):
    """Separate newly recovered predictions from transfer cases correct at the outset."""
    for route in a.groups():
        source,attack=route
        for phase in study.items:
            for name in study.items[phase][route]["stages"]:
                if phase=="shared" and name=="ddim01":
                    continue
                for head in ("original","probe"):
                    src_ok=study.hit(a.CLEAN,"raw",source,head)
                    src_raw=study.hit(route,"raw",head=head)
                    src_hit=study.hit(route,name,phase=phase,head=head)
                    for reader in p.READERS:
                        if reader==source:
                            continue
                        clean=study.hit(a.CLEAN,"raw",reader,head)
                        raw=study.hit(route,"raw",reader,head)
                        hit=study.hit(route,name,reader,head,phase)
                        eligible=clean & ~raw
                        double=eligible & src_ok & ~src_raw
                        yield dict(source=source,attack=attack,reader=reader,head=head,stage=a.view(name),
                                   n=len(raw),before=int(raw.sum()),after=int(hit.sum()),eligible=int(eligible.sum()),
                                   recovered=int((eligible & hit).sum()),lost=int((raw & ~hit).sum()),
                                   gained=int((~raw & hit).sum()),both_eligible=int(double.sum()),
                                   both_recovered=int((double & hit & src_hit).sum()))


def run(cfg):
    study=a.Study(cfg,a.ALL)
    report=dict(sample=json_hash(study.ids),code=e.code(__file__,spatial.__file__),
                images=confirm_images(study),tables={})
    for name,rows in (("overlap",overlap(cfg,study)),("sensitivity",sensitivity(study)),
                      ("classes",per_class(study)),("margins",margin_parts(study)),("macro",macro(study)),
                      ("transfer",transfer(study))):
        report["tables"][name]=a.save(name,list(rows))
    atomic_json(p.TABLES/"checks.json",report)
    print("independently verified",report["images"],"image endpoints")
