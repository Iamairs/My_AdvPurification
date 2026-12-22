"""Score every frozen variant on the same held-out floating point DDIM endpoints."""
import argparse
from pathlib import Path
import time

import torch

from paths import (BASE, DOC, MOBILE, OUT, classifier, file_hash, init, json_hash, read,
                   source, write_once)
from data import evaluation, extension, gpu_memory, load, save, since, valid, dev_data
from systems import methods, resolve_system
from cross_vehicle import get_vv
from audit_transport_geometry import mobile_classifier
from advpur.research.diffpure.aspect_discrimination.features import encode, margin


def scenarios(spec, stage):
    if stage in ("test","repeat","mobile"):
        data = evaluation(spec, "test" if stage=="mobile" else stage)
    elif stage=="vv":
        data = get_vv(spec)[0]
    elif stage=="val":
        data = dev_data(spec,"val")
    elif stage in ("transfer","vp"):
        data = extension(spec,stage)
    else:
        raise ValueError(stage)
    return data


def stage_key(data, stage, spec):
    digests = {}
    if stage in ("vp","transfer"):
        digests[stage]=read(BASE/stage/"protocol.json")["source"]
    if stage=="vv":
        digests["vv"]=read(OUT/"vv/complete.json")["protocol"]
    return dict(stage=stage, ids=data["ids"], labels=data["y"].tolist(),
                classes=spec["classifier"]["classes"], source=json_hash(spec),
                extra=digests, code=file_hash(Path(__file__)))


def images_to_device(data, device):
    return {key:v.to(device) for key,v in data.items() if key not in ("ids","y")}


@torch.no_grad()
def score(net, adapter, images, labels, is_mobile):
    scores = {}
    for route, x in images.items():
        # Raw rows answer how the classifier alone changes without a purification step.
        post = adapter is not None and not route.startswith("raw")
        rows = []
        for chunk,y in zip(x.split(64),labels.split(64)):
            z = adapter(chunk) if post else chunk
            if is_mobile:
                logits = net(z)
            else:
                _, logits = encode(net,z)
            delta = (z-chunk).flatten(1)*255
            rms = delta.square().mean(1).sqrt()
            peak = delta.abs().amax(1)
            rows.append(torch.stack((logits.argmax(1), margin(logits,y),logits[:,1]-logits[:,7],rms,peak),dim=1))
        merged = torch.cat(rows).cpu()
        if not torch.isfinite(merged).all() or merged[:,4].max()>8.0001:
            raise ValueError(f"Invalid edit or non-finite measurement at {route}")
        scores[route] = dict(pred=merged[:,0].long(),margin=merged[:,1],gap=merged[:,2],
                             edit=merged[:,3],peak=merged[:,4])
    return scores


def run(args):
    init(args.device,.21)
    start = time.monotonic()
    spec = source()
    base = classifier(spec,args.device)
    for stage in args.stages:
        data = scenarios(spec,stage)
        folder = OUT/"fixed"/stage
        identity = stage_key(data,stage,spec)
        is_mobile = stage=="mobile"
        if is_mobile:
            digest = read(BASE/"transfer/protocol.json")["cache"]["mob8"]["classifier_sha256"]
            mobile = mobile_classifier(MOBILE,spec,digest).to(args.device)
            identity["target"] = digest
        write_once(folder/"protocol.json",identity)
        images,labels = images_to_device(data,args.device),data["y"].to(args.device)
        for name in args.methods or methods(spec):
            if is_mobile and not (name=="ddim" or "image_" in name):
                continue
            net,adapter,sha = resolve_system(name,spec,base,args.device)
            key = [json_hash(identity),name,sha]
            path = folder/(name+".pt")
            if valid(path,key):
                continue
            clock = time.monotonic()
            scores = score(mobile if is_mobile else net,adapter,images,labels,is_mobile)
            counts = {k:int((v["pred"]==data["y"]).sum()) for k,v in scores.items()}
            info = dict(scores=scores,name=name,seconds=since(clock),peak=gpu_memory(args.device))
            save(path,info,key)
            print(stage,name,counts,since(start),info["peak"],flush=True)
            del net,adapter
        del data,images,labels


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--stages",nargs="+",default=["test","val","repeat","transfer","mobile","vv"])
    p.add_argument("--methods",nargs="+")
    run(p.parse_args())
