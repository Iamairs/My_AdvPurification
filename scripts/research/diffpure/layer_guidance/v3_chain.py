"""Serialized direct-gradient evaluations with EOT, paired decisions and resumable blocks."""
import argparse
import time
from pathlib import Path

import torch

from experiment import (atomic_json, evaluation, file_hash, gpu_memory, json_hash, load, paths,
                        read, save, source, write_rows)
from data import valid
from v3_cache import DEST, OUT, setup
from v3_common import build, gr
from v3_learn import restore_heads
from v3_risk import restore_risk
from advpur.research.diffpure.response_pipeline import Pipeline, ddim
from advpur.common.attacks import pgd
from summarize_adaptive import matched
import adaptive

BATCH = 4
REPEATS = 5
NAMES = ("ddim","bank","continuous","shrink","learned","fusion","risk","fusion2","calibrated","hard")
SOURCES = ("learned","shrink","fusion","continuous","ddim","calibrated","bank","risk")
PROTOCOL = dict(pilot=(20,2,1),stress=(20,2,1),confirm=(40,4,2),strong=(60,8,2),
                radius=(20,2,1),smoke=(1,1,1))
BASE = OUT/"chain"


def config(stage,radius,loss,name):
    n,eot,restarts = PROTOCOL[stage]
    return dict(norm="linf",epsilon=radius/255,step_size=2/255,steps=n,restarts=restarts,
                eot=1 if name=="bank" else eot,random_start=True,loss=loss)


def cohort(stage):
    record = read(DEST/"cohort.json")
    if record != read(OUT/"cohort.json"):
        raise ValueError("Changed test IDs")
    if stage=="smoke":
        return read(DEST.parents[1]/"v2/results/direct_protocol.json")["previous"]["ids"][:4]
    if stage=="strong":
        return record["confirm"][:20]
    return record["pilot" if stage=="radius" else stage]


def models(device,spec):
    net,_,_ = build(spec,device,False)
    pur = paths.purifier(spec,device)
    cfg,heads = restore_heads(device)
    if read(DEST/"selection.json")["single"]!=cfg["single"]:
        raise ValueError("Unfrozen method")
    primary = heads[cfg["single"]]
    risk = restore_risk(device)
    return {name:Pipeline(net,pur,risk if name=="risk" else primary,cfg["soft"],
                    "learned" if name=="risk" else name).eval().requires_grad_(False)
            for name in SOURCES}


@torch.no_grad()
def replay(models,x,seed,repeats=REPEATS):
    torch.manual_seed(seed)
    sums = {}
    primary = models["learned"]
    for _ in range(repeats):
        z = ddim(primary.purifier,x,torch.randn_like(x))
        values = primary.outputs(x,z,[k for k in NAMES if k not in ("risk","fusion2","hard")])
        other = models["risk"].outputs(x,z,["learned","fusion"])
        values.update(risk=other["learned"],fusion2=other["fusion"])
        for k,r in values.items():
            if not torch.isfinite(r).all():
                raise ValueError("Nonfinite decision")
            sums[k] = sums.get(k,0)+r
    result = {k:(r/repeats).argmax(1).cpu() for k,r in sums.items()}
    w = primary.response.reference(x)[-1].cpu()
    result["hard"] = torch.where(w>=.5,result["bank"],result["ddim"])
    return result


def metadata(stage,radius,ids,spec,device):
    return dict(stage=stage,radius=radius,ids=ids,device=device,source=json_hash(spec),batch=BATCH,
                draws=REPEATS,classification="mean network output, hard selects after averaging",
                methods=list(NAMES),torch=str(torch.__version__),
                code={p.name:file_hash(p) for p in (Path(__file__),Path(gr.__file__),
                      Path(gr.__file__).with_name("response_pipeline.py"),Path(pgd.__file__),
                      Path(adaptive.__file__),DEST/"selection.json",DEST/"heads.json",DEST/"risk_head.json",
                      OUT.parent/"v2/banks.pt")})


def seed_for(stage,j):
    return 1250000+list(PROTOCOL).index(stage)*100000+j


def verify(rec,ids,clean,y,budget):
    if rec["ids"]!=ids or not torch.equal(y,rec["label"]):
        raise ValueError("Wrong block")
    adv = rec["adv"]
    diff = (adv-clean).abs().flatten(1).amax(1)
    if (adv.shape!=clean.shape or not torch.isfinite(adv).all() or adv.min()<0 or adv.max()>1
            or diff.max()>budget+2e-6 or not torch.equal(diff,rec["linf"])):
        raise ValueError("Invalid budget")
    if not torch.isfinite(rec["grad"]).all() or rec["grad"].min()<=0:
        raise ValueError("Disconnected gradient")
    if set(rec["pred"])!=set(NAMES):
        raise ValueError("Incomplete decision")
    for p in rec["pred"].values():
        if p.shape!=y.shape or p.min()<0 or p.max()>=10:
            raise ValueError("Wrong decision shape")


def compute(models,origin,x,y,ids,stage,j,cfg,device):
    start = time.monotonic()
    name = origin.split("_")[0]
    net = models[name] if name!="clean" else None
    seed = seed_for(stage,j)
    if net is not None:
        grad = adaptive.check(net,x,y,seed+10000)
        torch.manual_seed(seed+20000+(3000 if cfg["loss"]=="ce" else 0))
        adv = pgd.pgd_eot(net,x,y,cfg)
    else:
        grad,adv = torch.ones_like(y,dtype=torch.float).cpu(),x
    pred = replay(models,adv,seed)
    if net is not None and j==0:
        torch.manual_seed(seed)
        ref = pgd.mean_logits(net,adv,REPEATS).argmax(1).cpu()
        if not torch.equal(pred[name],ref):
            raise ValueError(f"Different reader on replay {origin}")
    return dict(ids=ids,label=y.cpu(),adv=adv.cpu(),pred=pred,grad=grad,
                linf=(adv-x).abs().flatten(1).amax(1).cpu(),seconds=round(time.monotonic()-start,3),
                peak=gpu_memory(device))


def run(args):
    device = args.device
    setup(device)
    spec = source()
    ids = cohort(args.stage)
    table = evaluation(spec)
    lookup = {s:i for i,s in enumerate(table["ids"])}
    ix = [lookup[s] for s in ids]
    raw,y = table["raw"][ix],table["y"][ix]
    del table
    name = args.stage+"_"+str(args.radius)
    root = BASE/name
    meta = metadata(args.stage,args.radius,ids,spec,device)
    paths.write_once(root/"protocol.json",meta)
    paths.write_once(DEST/"chain"/name/"protocol.json",meta)
    models_ = models(device,spec)
    origins = ["clean"]+[k+"_"+loss for loss in args.loss for k in args.methods]
    for j in range(0,len(ids),BATCH):
        sl = slice(j,j+BATCH)
        for origin in origins:
            method,_,loss = origin.partition("_")
            cfg = config(args.stage,args.radius,loss or "margin",method)
            path = root/origin/f"{j:04d}.pt"
            key = [json_hash(meta),origin,cfg,j]
            if not valid(path,key):
                rec = compute(models_,origin,raw[sl].to(device),y[sl].to(device),
                              ids[sl],args.stage,j,cfg,device)
                verify(rec,ids[sl],raw[sl],y[sl],cfg["epsilon"])
                save(path,rec,key)
                print(name,j,origin,rec["seconds"],rec["peak"],
                      {k:int((v==rec["label"]).sum()) for k,v in rec["pred"].items()},flush=True)
            else:
                rec = load(path,key)
                verify(rec,ids[sl],raw[sl],y[sl],cfg["epsilon"])
        atomic_json(root/"progress.json",dict(completed=j+len(ids[sl]),n=len(ids),origins=origins,
                                             updated=time.time()))
    from v3_report import report
    report(name,origins)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device")
    parser.add_argument("stage",choices=PROTOCOL)
    parser.add_argument("--methods",nargs="+",choices=SOURCES,default=list(SOURCES))
    parser.add_argument("--radius",type=int,choices=(4,8,12),default=8)
    parser.add_argument("--loss",nargs="+",choices=("margin","ce"),default=["margin"])
    run(parser.parse_args())
