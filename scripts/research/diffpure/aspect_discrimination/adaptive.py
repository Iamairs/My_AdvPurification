"""Paired fresh-noise direct-gradient DDIM evaluation of frozen single-image methods."""
import argparse
import time
from pathlib import Path

import torch

from paths import OUT, DOC, atomic_json, classifier, file_hash, init, json_hash, purifier, read, source, write_once
from data import evaluation, gpu_memory, load, save, since, valid
from systems import chain_for
from advpur.common.attacks import pgd
from advpur.research.diffpure.aspect_discrimination import chain

PRIMARY = ("ddim", "image_near_8101", "image_same_8101", "image_ce_8101",
           "clf_near_8101", "clf_same_8101", "clf_ce_8101",
           "image_supcon_8101", "clf_supcon_8101", "clf_clean_8101")


def cohort(spec, count):
    data = evaluation(spec)
    catalog = read(OUT/"catalog.json")
    if catalog["source"] != json_hash(spec):
        raise ValueError("Unexpected data")
    lookup = {k:i for i,k in enumerate(data["ids"])}
    ids = catalog["held"][:count]
    ix = torch.tensor([lookup[sid] for sid in ids])
    if (len(ids)!=count or len(set(ids))!=count or not torch.all(
            torch.bincount(data["y"][ix],minlength=10)==count//10)):
        raise ValueError("Unbalanced cohort")
    return {key:data[key][ix] for key in ("raw","raw_pgd","raw_aa","y")},ids


def protocol(spec, args, ids):
    cfg = dict(norm="linf",epsilon=8/255,step_size=2/255,steps=20,restarts=1,
               eot=args.eot,random_start=True,loss=args.loss)
    return dict(source=json_hash(spec),batch=args.batch,ids=ids,config=cfg,
                repeats=5,check=188002,search=191050,decision=201061,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(chain.__file__),Path(pgd.__file__))})


def check(net,x,y,seed):
    torch.manual_seed(seed)
    v = x.detach().requires_grad_(True)
    logits = net(v)
    gradient = torch.autograd.grad(logits.gather(1,y[:,None]).sum(),v)[0]
    norms = gradient.flatten(1).norm(dim=1)
    if not torch.isfinite(norms).all() or not (norms>0).all():
        raise ValueError("Invalid per-sample direct gradient")
    torch.manual_seed(seed)
    with torch.no_grad():
        torch.testing.assert_close(net(x), logits.detach(), atol=1e-5,rtol=1e-5)
    return norms.cpu()


def score(net,pack,y,start,repeats):
    result = {}
    for route,image in pack.items():
        torch.manual_seed(start)
        logits = pgd.mean_logits(net,image,repeats)
        result[route] = logits.argmax(1).cpu()
    return result


def run(args):
    init(args.device,.52)
    spec = source()
    base, pur = classifier(spec,args.device),purifier(spec,args.device)
    data, ids = cohort(spec,args.count)
    meta = protocol(spec,args,ids)
    dest = OUT / f"adaptive_{args.loss}_eot{args.eot}_n{args.count}_b{args.batch}"
    write_once(dest/"protocol.json",meta)
    start = time.monotonic()
    for name in args.methods:
        net,digest = chain_for(name,spec,pur,base,args.device)
        folder = dest/name
        key = [json_hash(meta),name,digest]
        count = dict(clean=0,pgd=0,aa=0,adaptive=0)
        elapsed = 0
        for j in range(0,len(ids),args.batch):
            path = folder/f"{j:03d}.pt"
            part = slice(j,j+args.batch)
            y = data["y"][part].to(args.device)
            if valid(path,[*key,j]):
                record = load(path,[*key,j])
            else:
                clock = time.monotonic()
                x = data["raw"][part].to(args.device)
                grad = check(net,x,y,meta["check"]+j)
                torch.manual_seed(meta["search"]+j)
                adv = pgd.pgd_eot(net,x,y,meta["config"])
                inputs = dict(clean=x,pgd=data["raw_pgd"][part].to(args.device),
                              aa=data["raw_aa"][part].to(args.device),adaptive=adv)
                preds = score(net,inputs,y,meta["decision"]+j,meta["repeats"])
                record = dict(ids=ids[part],y=y.cpu(),grad=grad,adv=adv.cpu(),pred=preds,seconds=since(clock),
                              linf=(adv-x).abs().flatten(1).amax(1).cpu(),peak=gpu_memory(args.device))
                save(path,record,[*key,j])
            if (record["ids"] != ids[part] or not torch.equal(y.cpu(),record["y"]) or
                    not torch.all(record["linf"]<=8/255+2e-6)):
                raise ValueError("Unmatched batch or perturbation budget violation")
            for k,p in record["pred"].items():
                count[k] += int((p==record["y"]).sum())
            elapsed += record["seconds"]
            print(name,j+len(y),count,record["seconds"],since(start),record["peak"],flush=True)
            atomic_json(dest/"progress.json",dict(name=name,done=j+len(y),n=len(ids),counts=count,
                                                total_seconds=since(start),peak=record["peak"]))
        atomic_json(folder/"complete.json",dict(key=key,counts=count,seconds=elapsed))
        del net


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--batch",type=int,default=20)
    p.add_argument("--count",type=int,default=100,choices=range(10,101,10))
    p.add_argument("--loss",default="ce",choices=("ce","margin"))
    p.add_argument("--eot",type=int,default=2,choices=(2,4,8))
    p.add_argument("--methods",nargs="+",default=PRIMARY)
    run(p.parse_args())
