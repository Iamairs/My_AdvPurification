"""Read immutable chip-level records and compare frozen decisions on the same sample IDs."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import hashlib

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.config import ROOT
from .. import first_geometry as fg, resources
from ..spatial import audit
from ..resources import read_json
from . import engine as e, first, probes as pr, protocol as p, restore

ALL = ("first",*restore.PHASES)
CLEAN = (None,None)
QUALITY = ("rmse","ssim","bright_iou","edge_cos")
HEADS = ("original","probe","raw_probe","centered","center","pgd_probe","alternate",
         "weak_reg","strong_reg","permuted")


def mean(x):
    return float(x.double().mean()) if x.numel() else ""


def median(x):
    return float(x.double().quantile(.5)) if x.numel() else ""


def correct(pred,y):
    if pred.shape != y.shape or pred.min()<0 or pred.max()>9:
        raise ValueError("Invalid predictions")
    return pred == y


def entries(record, stage, key):
    return record["stages"][stage]["readers"][key]


def pred(record, stage, key, head="probe"):
    return entries(record, stage, key)["pred"][head]


def paired(a,b):
    """a is the baseline, b is the changed condition."""
    if a.shape != b.shape or a.dtype != torch.bool or b.dtype != torch.bool:
        raise ValueError("Not paired binary observations")
    return dict(first_only=int((a & ~b).sum()),second_only=int((~a & b).sum()),
                both=int((a & b).sum()), neither=int((~a & ~b).sum()))


def groups():
    return [(k,a) for k,a in e.routes()]


def view(stage):
    return stage.split("__")[0]+"_guided" if "__" in stage else stage


def normalized_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()


def save(name,rows):
    if not rows or any(list(row) != list(rows[0]) for row in rows):
        raise ValueError(f"Inconsistent columns in {name}")
    path = p.TABLES/(name+".csv")
    p.SAVE(path,rows)
    return normalized_hash(path)


def read(name):
    with (p.TABLES/(name+".csv")).open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle))


class Study:
    def __init__(self,cfg,phases=("first",)):
        self.cfg = cfg
        self.ids = read_json(p.TABLES/"protocol.json")
        self.labels = torch.arange(10).repeat(self.ids["n"]//10)
        if (len(self.labels) != 200 or self.ids["test_ids"] != json_hash(self.ids["ids"])
                or len(set(self.ids["ids"])) != len(self.labels)):
            raise ValueError("Invalid test protocol")
        self.index, self.items = {}, {}
        self.draws = audit.indices(len(self.labels))
        for phase in phases:
            self.add(phase)

    def add(self,phase):
        root = p.folder(self.cfg)/phase
        index = self.index[phase] = read_json(root/"index.json")
        stamp = index["stamp"]
        if (stamp["phase"] != phase or stamp["protocol"] != json_hash(self.ids)
                or stamp["arithmetic"]["policy"] != "strict_fp32"
                or any(file_hash(ROOT/path) != digest for path,digest in stamp["code"].items())):
            raise ValueError(f"Unexpected source code or inputs for {phase}")
        if phase != "first":
            main = self.index["first"]["stamp"]
            if any(stamp["fields"][k] != main["fields"][k] for k in ("train","test")):
                raise ValueError("Unpaired fields")
        records = self.items[phase] = {}
        for route in [CLEAN,*groups()]:
            data = records[route] = e.restore(e.filename(root,*route),stamp)
            stages = first.STAGES if phase == "first" else restore.stages(phase,route[0])
            if list(data["stages"]) != list(stages):
                raise ValueError("Missing stage")
            for stage,row in data["stages"].items():
                if set(row["readers"]) != set(p.READERS):
                    raise ValueError("Incomplete reader matrix")
                for key,item in row["readers"].items():
                    g = item["geom"]
                    if (not torch.equal(g["crossed"],g["ok"] & (g["pressure"]>=1))
                            or not torch.equal(g["ok"],g["clean_gap"]>0)
                            or (g["crossed"] & (g["gap"]>0)).any()):
                        raise ValueError("Inconsistent boundary geometry")
                    for kind,prediction in item["pred"].items():
                        correct(prediction,self.labels)
                    if phase == "shared" and stage == "ddim01":
                        other = entries(self.items["first"][route],stage,key)
                        torch.testing.assert_close(item,other,rtol=0,atol=0)

    def output(self,route,stage,key=None,head="probe",phase="first"):
        return pred(self.items[phase][route],stage,key or route[0],head)

    def hit(self,*args,**kwargs):
        return correct(self.output(*args,**kwargs),self.labels)

    def compare(self,name,contrasts):
        """Pool repeated views *within* each chip before stratified paired resampling."""
        samples = []
        for route,(before,after) in contrasts.items():
            a,b = before.bool(),after.bool()
            if a.shape != self.labels.shape or b.shape != self.labels.shape:
                raise ValueError("Unpaired comparison")
            samples.append((route,a,b))
        for label,key in [("overall","all")]+[("reader",v) for v in p.READERS]+[("attack",v) for v in p.ATTACKS]:
            chosen = [(a,b) for (r,t),a,b in samples if label == "overall" or
                      (label=="reader" and r==key) or (label=="attack" and t==key)]
            if not chosen:
                continue
            a,b = [torch.stack(v).double().mean(0)*100 for v in zip(*chosen,strict=True)]
            result = audit.interval((b-a).numpy(),self.draws)
            yield dict(contrast=name,by=label,key=key,routes=len(chosen),n=len(a),before=mean(a),after=mean(b),
                       **result)

    def statistics(self,phase):
        return {(row["stage"],row["reader"]):row for row in self.index[phase]["models"]}


def geometry(study,phases):
    """Report treatment effects on all chips and on identical clean-correct subgroups."""
    for phase in phases:
        stats = study.statistics(phase)
        for route in groups():
            source,attack = route
            data = study.items[phase][route]
            for stage in data["stages"]:
                if stage=="ddim01" and phase=="shared":
                    continue
                g = entries(data,stage,source)["geom"]
                raw = entries(study.items["first"][route],"raw",source)["geom"]
                stat = stats[stage,source]
                same = g["ok"] & raw["ok"]
                observed = study.hit(route,stage,phase=phase)
                normal = study.hit(CLEAN,stage,source,phase=phase)
                if (not torch.equal(g["ok"],normal) or not torch.equal(g["crossed"],normal & ~observed)):
                    raise ValueError("Tied logits require separate reporting")
                yield dict(source=source,attack=attack,stage=view(stage),n=len(observed),
                           clean=int(normal.sum()),correct=int(observed.sum()),changed=int((~g["same"]).sum()),
                           crossed=int(g["crossed"].sum()),fixed=int((~normal & observed).sum()),
                           common=int(same.sum()),raw_crossed=int((same & raw["crossed"]).sum()),
                           current_crossed=int((same & g["crossed"]).sum()),
                           raw_pressure=median(raw["pressure"][same]),pressure=median(g["pressure"][same]),
                           clean_gap=median(g["clean_gap"][same]),gap=median(g["gap"][same]),
                           boundary_dist=median(g["clean_dist"][same]),shift=mean(g["length"]),
                           between=stat["between"],within=stat["within"],relative=mean(g["relative"]),
                           bias=stat["relative_bias"],logit_shift=mean(g["logit_shift"]),
                           cosine=median(g["harmful_cos"][same & (g["length"]>0)]))

def readouts(study,phases):
    """Test and clean decisions for all reader/source combinations on identical images."""
    y = study.labels
    for phase in phases:
        normal = study.items[phase][CLEAN]
        for route in groups():
            source,attack = route
            for stage,value in study.items[phase][route]["stages"].items():
                if stage=="ddim01" and phase=="shared":
                    continue
                for key,child in value["readers"].items():
                    before = entries(normal,stage,key)["pred"]
                    assert set(child["pred"]) == set(before)
                    row = dict(source=source,attack=attack,stage=view(stage),reader=key,n=len(y))
                    for head in HEADS:
                        for suffix,which in (("_clean",before),("",child["pred"])):
                            row[head+suffix] = int(correct(which[head],y).sum()) if head in which else ""
                    yield row


def image_quality(study,phases):
    y = study.labels
    for phase in phases:
        for route in groups():
            key,attack = route
            raw = study.items["first"][route]["stages"]["raw"]["metrics"]
            before = study.hit(route,"raw",head="original")
            clean = study.hit(CLEAN,"raw",key,"original")
            eligible = clean & ~before
            data = study.items[phase][route]
            for stage,group in data["stages"].items():
                if stage=="ddim01" and phase=="shared":
                    continue
                metrics = group["metrics"]
                better = {k:metrics[k]<raw[k] if k=="rmse" else metrics[k]>raw[k] for k in QUALITY}
                improved = torch.stack(list(better.values())).all(0)
                hits = {k:study.hit(route,stage,k,"original",phase) for k in p.READERS}
                paired = study.hit(CLEAN,stage,key,"original",phase)
                current = hits[key]
                all_ok = torch.stack(list(hits.values())).all(0)
                others = torch.stack([v for k,v in hits.items() if k!=key])
                recovered = eligible & current
                strict = recovered & improved
                ref = data["extra"].get("reference",{}).get(key) if "__" in stage else None
                common = dict(source=key,attack=attack,stage=view(stage),n=len(y),input_correct=int(before.sum()),
                               clean=int(paired.sum()),lost_clean=int((clean & ~paired).sum()),correct=int(current.sum()),
                               same_both=int((paired & current).sum()),eligible=int(eligible.sum()),
                               recovered=int(recovered.sum()),lost=int((before & ~current).sum()),
                               improved=int(improved.sum()),strict=int(strict.sum()),all_correct=int(all_ok.sum()),
                               all_strict=int((all_ok & strict).sum()),others_correct=mean(others),
                               reference=int(correct(ref,y).sum()) if ref is not None else "",
                               **{"better_"+k:int(v.sum()) for k,v in better.items()},
                               **{k:mean(metrics[k]) for k in (*QUALITY,"change")})
                for k in ("gain","ratio","bias","error"):
                    if phase=="first":
                        common[k]=""
                    else:
                        detail = data["extra"]["response"][stage]
                        common[k]=mean(detail[k][detail["nonzero"]])
                yield common


def crosscheck(study,rows):
    """Totals are checked directly against per-chip labels, including the near-tie archive audit."""
    for row in rows:
        source,attack,stage = (row[k] for k in ("source","attack","stage"))
        if row["n"] != 200 or not (row["all_strict"]<=row["strict"]<=row["recovered"]<=row["eligible"]):
            raise ValueError("Invalid image counts")
        if stage=="raw" and (row["correct"] != row["input_correct"] or row["recovered"]):
            raise ValueError("Unexpected control recovery")
        if row["eligible"] != int((study.hit(CLEAN,"raw",source,"original") &
                                  ~study.hit((source,attack),"raw",head="original")).sum()):
            raise ValueError("Changed eligibility")


def counts(groups):
    return {name:int(value.sum()) for name,value in groups.items()}


def check_archive(study):
    for route in groups():
        key,attack = route
        obj = study.items["first"][route]
        a = obj["extra"]
        prev = a["archived"]
        gaps = entries(obj,"raw",key)["geom"]["original_gap"].abs()
        current = pred(obj,"raw",key,"original")
        diff = current!=prev
        meta = study.ids["groups"][key+"/"+attack]
        if int((prev==study.labels).sum())!=meta["cached_correct"] or not torch.equal(diff,a["mismatch"]):
            raise ValueError("Archive audit failed")
        yield dict(source=key,attack=attack,n=len(prev),zero=meta["zero"],archived=meta["cached_correct"],
                   reproduced=int((current==study.labels).sum()),mismatch=int(diff.sum()),
                   l2=meta["mean_l2"],linf=meta["mean_linf"],median_abs_gap=median(gaps),
                   median_abs_gap_mismatch=median(gaps[diff]),max_abs_gap_mismatch=float(gaps[diff].max()) if diff.any() else "",
                   clean_pixel=int((a["pixel"]["clean"]==study.labels).sum()),
                   delta_pixel=int((a["pixel"]["delta"]==study.labels).sum()))

def controls(study):
    """Also compare the exact *same* original-clean subset for every decision."""
    y = study.labels
    for route in groups():
        key,attack = route
        main = study.items["first"][route]
        normal = study.items["first"][CLEAN]
        extra = main["extra"]
        valid = extra["response"]["nonzero"]
        for name in ("noise100","matched100","weak","train_zero","first","ddim01"):
            repeat = extra["repeat"][name]
            second_clean = normal["extra"]["repeat"][key][name]
            clean = pred(normal,name,key)
            actual = pred(main,name,key)
            conditions = [pred(normal,t,key)==y for t in ("raw","noise100","matched100","weak","train_zero","first","ddim01")]
            common = torch.stack(conditions).all(0)
            geom = entries(main,name,key)["geom"]
            common_hits = common & (actual==y)
            matched = valid & common
            row = dict(source=key,attack=attack,stage=name,clean=int((clean==y).sum()),
                       attacked=int((actual==y).sum()),same=int((clean==actual).sum()),
                       repeat_clean=int((second_clean["probe"]==y).sum()),
                       repeat_attacked=int((repeat["probe"]==y).sum()),
                       independent_agreement=int((clean==repeat["probe"]).sum()),
                       same_field_agreement=int((second_clean["probe"]==repeat["probe"]).sum()),
                       common=int(common.sum()),crossed=int((common & geom["crossed"]).sum()),
                       pressure=median(geom["pressure"][matched]),
                       retrieve=int(extra["retrieve"][name].sum()) if name in extra["retrieve"] else "",
                       retrieve_independent=int(repeat["retrieved"].sum()) if "retrieved" in repeat else "",
                       clean_independent=int(second_clean["retrieved"].sum()) if "retrieved" in second_clean else "")
            if row["common"] - int(common_hits.sum()) != row["crossed"]:
                raise ValueError("Geometry disagreement")
            yield row


def interventions(study):
    for route in groups():
        key,attack = route
        x = study.items["first"][route]["extra"]
        valid = x["response"]["nonzero"]
        rows = x["interventions"]["pred"]
        lengths = x["interventions"]["lengths"]
        y = study.labels
        if not torch.equal(rows["feature_actual"],rows["swap_actual"]):
            raise ValueError("Unpaired control")
        yield dict(source=key,attack=attack,n=len(y),nonzero=int(valid.sum()),
                   **{k:int(correct(v,y).sum()) for k,v in rows.items()},
                   other_donor=int((rows["swap_other_class"]==y.roll(1)).sum()),
                   **{"mean_length_"+k:mean(v[valid]) for k,v in lengths.items()},
                   max_match_error=float((lengths["matched_real"]-lengths["matched_frozen"]).abs().max()))


def responses(study):
    for route in groups():
        key,attack = route
        data = study.items["first"][route]["extra"]["response"]
        valid = data["nonzero"]
        for name in ("weak","train_zero","first"):
            values = {k:data[name+"_"+k][valid] for k in ("pre_gain","gain","pre_ratio","ratio","clipping","length")}
            yield dict(source=key,attack=attack,stage=name,nonzero=int(valid.sum()),
                       input_length=mean(data["input_length"][valid]),**{k:mean(v) for k,v in values.items()},
                       pre_negative=int((values["pre_gain"]<0).sum()),negative=int((values["gain"]<0).sum()),
                       max_equation_error=float(data["identity_error"].max()) if name=="first" else "")


def outcomes(study,route):
    """Boolean ablation results on the unfiltered chip denominator."""
    key = route[0]
    values = {name:study.hit(route,name) for name in first.STAGES}
    y = study.labels
    extras = study.items["first"][route]["extra"]
    values.update({k:v==y for k,v in extras["interventions"]["pred"].items()})
    for stage in ("first","train_zero","raw"):
        for head in ("original","raw_probe","alternate","centered","pgd_probe","permuted","center"):
            values[stage+"_"+head] = study.hit(route,stage,head=head)
        if stage != "raw":
            values[stage+"_repeat"] = extras["repeat"][stage]["probe"]==y
    if "shared" in study.items:
        for phase in restore.PHASES:
            for name in study.items[phase][route]["stages"]:
                for head,postfix in (("probe",""),("original","_original")):
                    values[view(name)+postfix] = study.hit(route,name,phase=phase,head=head)
                if "__" in name:
                    ref = study.items[phase][route]["extra"]["reference"][key]
                    values[view(name)+"_target"] = ref==y
    return values


def contrasts(study):
    primary = [(name,"first") for name in ("raw","noise100","matched100","weak","blur1","blur2","wiener","ddim01")]
    primary += [(name,"train_zero") for name in ("raw","first","noise100","matched100","weak","ddim01")]
    primary += [(name,tag) for tag in ("first","train_zero")
                for name in (tag+"_repeat",tag+"_raw_probe",tag+"_original",tag+"_alternate",tag+"_centered")]
    primary += [("pixel_frozen","first"),("pixel_matched_frozen","pixel_matched_real"),
                ("feature_short_frozen","feature_short_actual"),("pixel_orthogonal","first"),
                ("pixel_reflected","first"),("swap_other_class","first")]
    if "shared" in study.items:
        primary += [("ddim01","ddim10"),("ddim10","ddim20"),("ddim01","ddim20"),
                    ("train_zero","ddim20"),("local","joint"),("local_original","joint_original")]
        # Only compare guided outputs on reader/attack pairs having both audited regressors.
        for left,right in (("shared","direct75_120"),("direct75_20","direct75_120")):
            for suffix in ("_guided","_guided_original"):
                primary.append((left+suffix,right+suffix))
        for phase in restore.PHASES[:3]:
            base = "ddim20" if phase=="shared" else phase
            guided = phase+"_guided"
            primary += [(base,guided),(base+"_original",guided+"_original"),(guided+"_target",guided+"_original"),
                        ("raw",base),("first",base)]
    if len(primary)!=len(set(primary)):
        raise ValueError("Duplicate paired comparison")
    return primary


def comparisons(study):
    data = {route:outcomes(study,route) for route in groups()}
    paired_rows,summary = [],[]
    for before,after in contrasts(study):
        name = before+"_to_"+after
        values = {route:(row[before],row[after]) for route,row in data.items() if before in row and after in row}
        if not values:
            raise ValueError(f"Empty contrast {name}")
        for (key,attack),(a,b) in values.items():
            ci = audit.interval((b.double()-a.double()).numpy()*100,study.draws)
            paired_rows.append(dict(contrast=name,source=key,attack=attack,n=len(a),**paired(a,b),**ci))
        summary.extend(study.compare(name,values))
        for label,attacks in (("linf",p.ATTACKS[:3]),("l2",p.ATTACKS[3:])):
            subset = {route:t for route,t in values.items() if route[1] in attacks}
            overall = next(study.compare(name,subset))
            overall.update(by="family",key=label)
            summary.append(overall)
    return paired_rows,summary


def predictions(study):
    """Portable, digit-encoded per-chip decisions for the main reader only."""
    states = {}
    for phase,groups_out in study.items.items():
        for route,obj in groups_out.items():
            readers = p.READERS if route==CLEAN else (route[0],)
            for key in readers:
                name = key+"/"+(route[1] or "clean")
                result = states.setdefault(name,{})
                for stage in obj["stages"]:
                    if "__" in stage and stage.split("__")[1]!=key:
                        continue
                    row = entries(obj,stage,key)["pred"]
                    values = {h:pr.encode(v) for h,v in row.items() if h in ("probe","original")}
                    if view(stage) in result and result[view(stage)] != values:
                        raise ValueError("Unpaired repeated prediction")
                    if stage=="first":
                        values.update({h:pr.encode(row[h]) for h in ("centered","raw_probe","alternate")})
                    if stage in ("first","train_zero"):
                        second = obj["extra"]["repeat"]
                        if route==CLEAN:
                            second = second[key]
                        values["repeat"] = pr.encode(second[stage]["probe"])
                    if "__" in stage:
                        values["target"] = pr.encode(obj["extra"]["reference"][key])
                    result[view(stage)] = values
                if phase=="first" and route != CLEAN:
                    result["offline"] = {h:pr.encode(v) for h,v in obj["extra"]["interventions"]["pred"].items()}
                    result["archived"] = pr.encode(obj["extra"]["archived"])
    return states


def export(study):
    tables = {}
    phases = list(study.items)
    rows = list(image_quality(study,phases))
    crosscheck(study,rows)
    tables["images"] = save("images",rows)
    for name,fn in (("geometry",geometry),("readouts",readouts)):
        tables[name] = save(name,list(fn(study,phases)))
    for name,fn in (("archive",check_archive),("controls",controls),("interventions",interventions),
                    ("response",responses)):
        tables[name] = save(name,list(fn(study)))
    pairs,uncertainty = comparisons(study)
    tables["paired"] = save("paired",pairs)
    tables["intervals"] = save("intervals",uncertainty)
    snapshot = predictions(study)
    atomic_json(p.TABLES/"predictions.json",snapshot)
    atomic_json(p.TABLES/"evaluation.json",dict(
        inputs=json_hash(study.ids),phases=phases,protocols=study.index,
        bootstrap=dict(n=audit.SAMPLES,seed=audit.BOOTSTRAP_SEED,unit="stratified_test_id"),
        evaluator=e.code(__file__,audit.__file__),tables=tables,predictions=json_hash(snapshot)))
    print("verified",len(phases),"phases",len(rows),"image comparisons",len(pairs),"paired contrasts",flush=True)
    for row in uncertainty:
        if row["by"]=="overall":
            print(row["contrast"],*[round(row[k],2) for k in ("before","after","delta","low","high")])
