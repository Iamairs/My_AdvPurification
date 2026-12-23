"""Compare held-out candidates and score the per-image choice on two fresh noise sets."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,classifier,file_hash,init,json_hash,purifier,read,source
from data import load,save,since,valid,write_rows
import fusion_envelope as envelope
import template_verify
from template_bank import ROOT as TEMPLATE, SIZE
from compare_templates import load_bank
from report import csv_rows
import summarize_adaptive as report
import second_cohort
import matched_static
from systems import chain_for
from advpur.common.attacks import pgd
from advpur.research.diffpure.aspect_discrimination import cached_screen
from advpur.research.diffpure.aspect_discrimination import templates as t

CORE = ("ddim","image_near_8101","image_same_8101","clf_near_8101","clf_same_8101")
POST = ("post_angle","post_pixels_kpp","post_texture_balanced")
HYBRIDS = ("fusion_angle","post_angle","reference_angle","reference_texture_balanced",*POST[1:])
FIRST = (*CORE,*HYBRIDS)
SEEDS = (512305,522305,532305)


def template_candidates(spec,ids,data):
    all_ids = spec["ids"]["test"]
    k = "angle"
    cfg = read(DOC/"box_protocol.json")
    if cfg["source"]!=json_hash(spec):
        raise ValueError("Template verification source changed")
    tag = [json_hash(cfg),"test",k,file_hash(TEMPLATE/"angle.pt"),json_hash(all_ids)]
    raw = load(template_verify.SAVE/"test/angle.pt",tag)
    tag = [json_hash(envelope.protocol(spec)),"test",json_hash(all_ids)]
    env = load(envelope.DEST/"test.pt",tag)
    if any(all_ids!=[r["sample"] for r in pack["rows"]] for pack in (raw,env)):
        raise ValueError("Wrong template order")
    lookup = {s:i for i,s in enumerate(all_ids)}
    ind = [lookup[s] for s in ids]
    witness = {int(i):v for i,v in zip(raw["indices"],raw["points"])}
    clean = data["raw"]
    candidates = clean.clone()
    offset = (clean.shape[-1]-SIZE)//2
    expected = []
    bound = []
    for i,q in enumerate(ind):
        label = int(data["y"][i])
        r,c = raw["rows"][q],env["rows"][q]
        if r["label"]!=label or c["label"]!=label or r["status"]=="open":
            raise ValueError("Unconfirmed template outcome")
        if r["status"]=="error":
            point = witness[q]
            if hashlib.sha256(point.numpy().astype("<i4").tobytes()).hexdigest()!=r["sha256"]:
                raise ValueError("Template witness altered")
            candidates[i:i+1] = envelope.candidate(clean[i:i+1],point[None])
        expected.append(r["status"]=="robust")
        bound.append((c["protected"],c["forced_error"]))
    weights = load_bank(spec,k)
    hits = t.TemplateClassifier(weights)(candidates).argmax(1)==data["y"]
    if hits.tolist()!=expected:
        raise ValueError("Static counterexample replay failed")
    if not torch.equal(candidates[:,:,0:offset],clean[:,:,0:offset]):
        raise ValueError("Changed pixels outside support")
    inputs = dict(static=candidates,envelope=envelope.candidate(clean,env["points"][ind]))
    return inputs,torch.tensor(bound,dtype=torch.bool),hits


def control_candidate(spec,ids,data,bank):
    """Recompose the exact witness for each alternate static template rule."""
    from compare_templates import DEST
    meta = read(DOC/"appearance_run.json")
    if meta["source"]!=json_hash(spec):
        raise ValueError("Unexpected comparison source")
    all_ids = spec["ids"]["test"]
    payload = load(DEST/"test"/(bank+".pt"),[json_hash(meta),"test",bank,json_hash(all_ids)])
    if [r["sample"] for r in payload["rows"]]!=all_ids:
        raise ValueError("Unexpected witness IDs")
    points = {int(i):v for i,v in zip(payload["indices"],payload["points"])}
    lookup = {s:i for i,s in enumerate(all_ids)}
    expected = []
    x = data["raw"].clone()
    for j,s in enumerate(ids):
        i = lookup[s]
        r = payload["rows"][i]
        if r["status"]=="open" or r["label"]!=int(data["y"][j]):
            raise ValueError("Missing control verdict")
        if r["status"]=="error":
            if hashlib.sha256(points[i].numpy().astype("<i4").tobytes()).hexdigest()!=r["sha256"]:
                raise ValueError("Unexpected point hash")
            x[j:j+1] = envelope.candidate(x[j:j+1],points[i][None])
        expected.append(r["status"]=="robust")
    pred = t.TemplateClassifier(load_bank(spec,bank))(x).argmax(1)
    if (pred==data["y"]).tolist()!=expected:
        raise ValueError("Control counterexample replay failed")
    return x


def choose(scores,y):
    """Shape [candidates, batch, classes]. Prefer an error, then largest wrong-class gap."""
    if (scores.ndim!=3 or scores.shape[1]!=len(y) or not torch.isfinite(scores).all()
            or not len(scores) or scores.shape[2]<2 or y.ndim!=1):
        raise ValueError("Invalid replay logits")
    gap = torch.stack([pgd.loss_vector(v,y,"margin") for v in scores])
    wrong = scores.argmax(2)!=y[None,:]
    restricted = gap.masked_fill(~wrong & wrong.any(0)[None,:],-torch.inf)
    return restricted.argmax(0),gap


def replace_surround(center,surround):
    """Keep the raw template score fixed while changing what DDIM sees outside the crop."""
    if (center.shape!=surround.shape or center.ndim!=4 or center.shape[-1]!=center.shape[-2]
            or center.shape[-1]<SIZE or (center.shape[-1]-SIZE)%2):
        raise ValueError("Invalid image pair")
    start = (center.shape[-1]-SIZE)//2
    patch = slice(start,start+SIZE)
    result = surround.clone()
    result[:,:,patch,patch] = center[:,:,patch,patch]
    return result


def get_sources(confirm,spec,base):
    args = argparse.Namespace(count=100,batch=20,loss="margin",eot=4)
    if confirm:
        sources = {"margin":second_cohort.prepare(args)}
    else:
        sources = {"margin":report.setup(args)}
        args.loss,args.eot = "ce",2
        sources["ce"] = report.setup(args)
    _,data,ids,cfg,_ = sources["margin"]
    if any(info[2]!=ids or not torch.equal(info[1]["raw"],data["raw"]) for info in sources.values()):
        raise ValueError("Unpaired attack sources")
    template,bounds,hits = template_candidates(spec,ids,data)
    controls = {bank:control_candidate(spec,ids,data,bank) for bank in ("pixels_kpp","texture_balanced")}
    mode = "confirm" if confirm else "primary"
    raw_config = matched_static.protocol(spec)
    for bank in matched_static.BANKS:
        meta = sources["margin"][3]
        key = matched_static.key(raw_config,ids,mode,bank,meta["config"],meta["search"])
        controls["raw_"+bank] = load(matched_static.path(mode,bank,"margin"),key)["adv"]
    cache = {}
    def get(loss,name):
        if (loss,name) not in cache:
            digest = chain_for(name,spec,None,base,"cpu")[1]
            _,_,_,meta,root = sources[loss]
            _,_,record = report.gather(root,name,digest,meta,data,ids)
            cache[loss,name] = record["adv"]
        return cache[loss,name]
    def make(name):
        pool = dict(clean=data["raw"],fixed_pgd=data["raw_pgd"],fixed_aa=data["raw_aa"])
        for loss in sources:
            pool["own_"+loss] = get(loss,name)
        if name!="ddim":
            pool["ddim_margin"] = get("margin","ddim")
        if name in HYBRIDS:
            pool.update(template)
            pool.update(controls)
        if name in POST:
            for method in POST:
                if method!=name:
                    pool[method+"_margin"] = get("margin",method)
        if name=="fusion_angle":
            # These use only candidate inputs, never test-time metadata in the decision rule.
            for k,v in template.items():
                pool[k+"_ddim_surround"] = replace_surround(v,pool["ddim_margin"])
        if name.startswith("reference_"):
            for method in ("reference_angle","reference_texture_balanced"):
                if method!=name:
                    pool[method+"_margin"] = get("margin",method)
        if name in CORE:
            for alt in ("image_near_8101","image_same_8101","clf_near_8101","clf_same_8101"):
                if alt!=name:
                    pool[alt+"_margin"] = get("margin",alt)
        for v in pool.values():
            if (v.shape!=data["raw"].shape or not v.isfinite().all() or v.min()<0 or v.max()>1
                    or (v-data["raw"]).abs().max()>8/255+2e-6):
                raise ValueError("Non-admissible attack candidate")
        return pool
    return data,ids,make,bounds,hits


def fingerprint(v):
    return hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()


def common_indices(keys):
    """Remove only the first cohort's additional CE input, without changing tie order."""
    if keys.count("own_ce")!=1 or "own_margin" not in keys:
        raise ValueError("Expected one CE and one margin source")
    return [i for i,k in enumerate(keys) if k!="own_ce"]


@torch.no_grad()
def evaluate(net,batch,y,j,seeds,device,screen=None,check=False):
    inputs = torch.stack(list(batch.values())).to(device)
    def forward(v,seed):
        torch.manual_seed(seed+j)
        return pgd.mean_logits(net,v,5).cpu()
    verified = 0
    prior_hits = 0 if screen is None else screen.hits
    if screen is None:
        screening = torch.stack([forward(x,seeds[0]) for x in inputs])
    else:
        screening = torch.stack([screen.predict(net,v,x,seeds[0]+j) for v,x in zip(batch.values(),inputs)])
        if check:
            # One full, directly computed verification per chain, including all five draws.
            ix = list(batch).index("own_margin")
            torch.testing.assert_close(screening[ix],forward(inputs[ix],seeds[0]),atol=0,rtol=0)
            verified = len(y)
    choice,_ = choose(screening,y)
    indices = torch.arange(len(y),device=device)
    chosen = inputs[choice.to(device),indices]
    final = torch.stack([forward(chosen,s) for s in seeds[1:]])
    result = dict(screen=screening,final=final,checked=verified,
                  reused=0 if screen is None else screen.hits-prior_hits)
    if "own_ce" in batch:
        # The second cohort has no CE search. Repeat the first cohort with the
        # exact same candidate types as the second, using the same fresh draws.
        keep = common_indices(list(batch))
        reduced,_ = choose(screening[keep],y)
        alternative = inputs[torch.tensor(keep)[reduced].to(device),indices]
        result["common_final"] = (final if torch.equal(chosen,alternative) else
                                  torch.stack([forward(alternative,s) for s in seeds[1:]]))
    return result


def records(rep,y,bounds,name,keys,chosen_hit,ids):
    screen,final = rep["screen"],rep["final"]
    choice,gap = choose(screen,y)
    if final.shape!=(2,len(y),10) or not torch.isfinite(final).all():
        raise ValueError("Malformed decision")
    pred = screen.argmax(2)
    picked = pred[choice,torch.arange(len(y))]
    if not torch.equal(picked==y,(pred==y).all(0)):
        raise ValueError("Incorrect choice among screening candidates")
    p = final.argmax(2)
    pooled = final.mean(0).argmax(1)
    if name=="fusion_angle":
        hits = torch.cat((pred,p,pooled[None]),dim=0)==y
        if not hits[:,bounds[:,0]].all() or hits[keys.index("envelope"),bounds[:,1]].any():
            raise ValueError("Broken analytical bound")
    output = []
    for i,s in enumerate(ids):
        output.append(dict(method=name,sample=s,label=int(y[i]),static_robust=int(chosen_hit[i]),
            protected=int(bounds[i,0]),forced_error=int(bounds[i,1]),selected=keys[choice[i]],
            screening=int(picked[i]),fresh_a=int(p[0,i]),fresh_b=int(p[1,i]),fresh_10=int(pooled[i]),
            selected_gap=float(gap[choice[i],i])))
    return output,pred


def run(args,common=False):
    if common and (args.device or args.confirm):
        raise ValueError("The matched subset is read from the first cohort's saved decisions")
    init(args.device or "cpu",.40)
    spec = source()
    base = classifier(spec,"cpu")
    data,ids,make,bounds,hits = get_sources(args.confirm,spec,base)
    dest = "replay_confirm" if args.confirm else "replay_primary"
    seeds = [s+1000000*args.confirm for s in SEEDS]
    header = dict(source=json_hash(spec),ids=ids,seeds=seeds,batch=20,repeats=5,
                  code={p.name:file_hash(p) for p in (Path(__file__),Path(pgd.__file__),Path(matched_static.__file__),
                                                      Path(cached_screen.__file__))})
    storage = OUT/dest
    summary,candidates,images,paired,meta = [],[],[],[],{}
    groups = {}
    if args.device:
        netbase,pur = classifier(spec,args.device),purifier(spec,args.device)
        screen = cached_screen.EndpointScreen(pur,args.device)
    methods = args.methods or FIRST
    for name in methods:
        pool = make(name)
        keys = list(pool)
        if args.device:
            net,digest = chain_for(name,spec,pur,netbase,args.device)
        else:
            digest = chain_for(name,spec,None,base,"cpu")[1]
        if name in meta:
            raise ValueError("Repeated method")
        meta[name] = dict(method=name,model=digest,candidates=keys,inputs={k:fingerprint(v) for k,v in pool.items()})
        tag = [json_hash(header),json_hash(meta[name])]
        if common:
            keep = common_indices(keys)
            keys = [keys[i] for i in keep]
            meta[name]["candidates"] = keys
            del meta[name]["inputs"]["own_ce"]
        parts,preds = [],[]
        elapsed = checked = reused = 0
        for j in range(0,len(ids),20):
            sl = slice(j,j+20)
            path = storage/name/f"{j:03d}.pt"
            y = data["y"][sl]
            if not valid(path,[*tag,j]):
                if not args.device:
                    raise ValueError(f"Missing {name} batch {j}")
                start = time.monotonic()
                r = evaluate(net,{k:v[sl] for k,v in pool.items()},y,j,seeds,args.device,screen,j==0)
                save(path,dict(**r,seconds=since(start)),[*tag,j])
            rep = load(path,[*tag,j])
            if common:
                rep = dict(rep,screen=rep["screen"][keep],final=rep["common_final"])
            rr,pred = records(rep,y,bounds[sl],name,keys,hits[sl],ids[sl])
            parts.extend(rr)
            preds.append(pred)
            elapsed += rep["seconds"]
            checked += rep["checked"]
            reused += rep["reused"]
            print(name,j+len(rr),sum(r["fresh_10"]==r["label"] for r in parts),round(elapsed,2),flush=True)
        if checked!=20:
            raise ValueError("Missing screening replay control")
        if args.device:
            del net
        images.extend(parts)
        full = torch.cat(preds,1)
        for k,v in zip(keys,full):
            candidates.extend(dict(method=name,sample=s,label=int(data["y"][i]),candidate=k,
                                   prediction=int(v[i]),selected=int(parts[i]["selected"]==k)) for i,s in enumerate(ids))
        measures = {field:np.array([r[field]==r["label"] for r in parts])
                    for field in ("screening","fresh_a","fresh_b","fresh_10")}
        groups[name] = measures
        summary.append(dict(method=name,n=len(ids),candidates=len(keys),seconds=round(elapsed,2),
                            replay_checked=checked,reused_batches=reused,
                            **{k:int(v.sum()) for k,v in measures.items()},
                            differing_hits=int((measures["fresh_a"]!=measures["fresh_b"]).sum())))
    if args.device:
        print("Scored. Run without --device to check and archive all methods.")
        return
    dest = DOC/(dest+"_common" if common else dest)
    for name in groups:
        for key in groups[name]:
            paired.append(dict(method=name,ref="static_angle",route=key,
                               **report.matched(groups[name][key],hits.numpy())))
    for filename,rows in (("summary",summary),("pred",images),("candidates",candidates),
                          ("paired",report.compare(groups)+paired)):
        write_rows(dest/(filename+".csv"),rows)
    atomic_json(dest/"protocol.json",dict(config=header,methods=meta))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",help="Omit to verify and publish all rows from local caches")
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--methods",nargs="+")
    args = p.parse_args()
    run(args)
    if not args.confirm and not args.device:
        run(args,common=True)
