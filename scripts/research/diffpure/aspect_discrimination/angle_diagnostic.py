"""Separate true-class azimuth mismatch from weak class margins after the prediction."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from paths import DOC,atomic_json,file_hash,init,json_hash,read,source
from data import write_rows
from matched_views import rows,STAGES,contrasts,sector
from compare_templates import cases
from margin_train import trained
from template_bank import SIZE
from advpur.research.diffpure.aspect_discrimination import templates as t


def diagnose(x,y,az,w):
    """Oracle label restricts which component is inspected, never the class decision."""
    t.check_precision(w)
    if w.shape[1]!=24:
        raise ValueError("Expected 24 directional slots")
    flat = w.flatten(0,1).double()
    raw = (t.to_pixels(x,SIZE).double() @ flat.T).long()
    scores = raw.view(len(y),len(w),24)
    prediction = scores.max(2).values.argmax(1)
    i = torch.arange(len(y))
    own,which = scores[i,y].max(1)
    bad = torch.arange(len(flat))[None]//24!=y[:,None]
    other,rival = raw.masked_fill(~bad,torch.iinfo(raw.dtype).min).max(1)
    dist = torch.cdist(flat,flat,p=1).long()[y*24+which]
    worst,challenge = (raw+8*dist).masked_fill(~bad,torch.iinfo(raw.dtype).min).max(1)
    # This margin lower bound uses a fixed clean winner, not the full verifier.
    den = t.SCALE*255
    to_gap = lambda z: (z.double()/den).numpy()
    delta = lambda a:torch.remainder(az-a*15+180,360).sub(180).abs().numpy()
    return dict(prediction=prediction.numpy(),own_sector=which.numpy(),rival_class=(rival//24).numpy(),
                own_deg=delta(which),rival_deg=delta(rival%24),gap=to_gap(own-other),
                threat_gap=to_gap(own-raw[i,challenge]),penalty=to_gap(8*dist[i,challenge]),
                lower=to_gap(own-worst))


def run():
    init("cpu",.1)
    spec = source()
    w = trained(spec,"angle",8)
    meta = {(r["split"],r["sample"]):r for f in ("soc_angles","vv_angles","external_chips") for r in rows(f)}
    states = {(r["stage"],r["sample"]):r for r in rows("margin_status")}
    obs,summary = [],[]
    cells = defaultdict(lambda:defaultdict(list))
    for stage in STAGES:
        data,_ = cases(spec,stage)
        labels = data["y"]
        ids = data["ids"]
        info = [meta[stage,s] for s in ids]
        if [int(r["label"]) for r in info]!=labels.tolist():
            raise ValueError("Bad angle alignment")
        az = torch.tensor([float(r["az"]) for r in info],dtype=torch.double)
        v = diagnose(data["raw"],labels,az,w)
        for i,sid in enumerate(ids):
            z = states[stage,sid]
            state = z["angle_8"]
            item = {k:u[i].item() for k,u in v.items()}
            if ((state!="C")!=(item["prediction"]==int(z["label"])) or state not in ("R","C","E")
                    or (item["lower"]>t.GUARD and state!="R")
                    or abs(item["lower"]-item["threat_gap"]+item["penalty"])>1e-10):
                raise ValueError("Inconsistent decision or lower bound")
            r = info[i]
            group = (stage,r["name"],r["serial"],int(float(r["depression"])))
            near = item["own_deg"]<=15
            values = dict(clean=state!="C",robust=state=="R",near=near,opposite=item["own_deg"]>=165,
                          near_and_robust=near and state=="R",near_and_clean=near and state!="C",
                          near_and_fail=near and state!="R",wrong_near=item["rival_deg"]<=15,
                          **{k:item[k] for k in ("gap","threat_gap","penalty","lower")})
            cells[group][sector(float(az[i]))].append(values)
            obs.append(dict(stage=stage,sample=sid,label=int(z["label"]),state=state,**item))
    if len(obs)!=9855 or not all(len(v)==24 for v in cells.values()):
        raise ValueError("Angular coverage lost")
    keys = list(values)
    avg = lambda items:{k:sum(r[k] for r in items)/len(items) for k in keys}
    by_group = {g:avg([avg(part) for part in bins.values()]) for g,bins in cells.items()}
    groups = defaultdict(lambda:defaultdict(list))
    for contrast,left,right in contrasts(cells):
        groups[contrast][left[1]].append((left,right))
    for name,classes in sorted(groups.items()):
        for side in (0,1):
            result = avg([avg([by_group[pair[side]] for pair in pairs]) for pairs in classes.values()])
            n = sum(sum(len(v) for v in cells[g].values())
                    for g in {p[side] for pairs in classes.values() for p in pairs})
            summary.append(dict(comparison=name,stage="ref" if not side else "target",n=n,**result,
                                robust_given_near=result["near_and_robust"]/result["near"],
                                clean_given_near=result["near_and_clean"]/result["near"],
                                near_given_fail=result["near_and_fail"]/(1-result["robust"])))
    for r in rows("matched_views"):
        if r["bank"]=="angle" and r["training"]=="worst":
            for stage,key in (("ref","ref_pct"),("target","pct")):
                v, = [s for s in summary if s["comparison"]==r["comparison"] and s["stage"]==stage]
                if abs(v[r["metric"]]*100-float(r[key]))>1e-5:
                    raise ValueError("Standardization differs")
    write_rows(DOC/"angle_diagnostic.csv",summary)
    write_rows(DOC/"angle_images.csv",obs)
    atomic_json(DOC/"angle_diagnostic_protocol.json",dict(source=json_hash(spec),train=json_hash(read(DOC/"margin_protocol.json")),
        code=file_hash(Path(__file__)),bank="angle_8",degrees=15,sectors=24,grouped=len(cells),
        reference=file_hash(DOC/"matched_views.csv")))
    print("Checked",len(obs),"chips and",len(summary),"standardized conditions")


if __name__=="__main__":
    run()
