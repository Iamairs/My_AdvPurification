"""Frozen classification, trajectory geometry and post-hoc ray tests on cached CIFAR views."""
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.common.artifacts import atomic_json, seed_everything, file_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.cifar10_readout import protocol as p, prior, observation, measure
from advpur.research.diffpure.cifar10_readout.levels import evaluate as ev, chain, fit

import gzip
import json
from advpur.research.diffpure.cifar10_readout import displacement as d
from trace_direction import TEMP, OUT


def taps(net, image):
    rows = {}
    handles = [getattr(net.backbone,"layer"+str(i)).register_forward_hook(
        lambda mod,args,value,k=i: rows.__setitem__("L"+str(k),value)) for i in range(1,5)]
    try:
        logits = net(image)
    finally:
        for h in handles:
            h.remove()
    pooled = rows["L4"].mean((2,3))
    torch.testing.assert_close(net.backbone.fc(pooled),logits)
    return dict(pixel=image,**rows,deep=pooled),logits


def values(record):
    return {k:v.tolist() if v.dtype==torch.bool else [round(f,7) for f in v.tolist()] for k,v in record.items()}


@torch.no_grad()
def evaluate(net, test, data, device, independent):
    labels = test.labels.to(device)
    x, clean_logits = taps(net,data["clean"][0].to(device))
    decisions, geometry = {}, {}
    for route, views in data.items():
        a, z = taps(net,views[0].to(device))
        pred, stats = {}, {}
        last = None
        nz = (x["pixel"]!=a["pixel"]).flatten(1).any(1)
        for name, image in d.images(views, independent).items():
            f, logits = taps(net,image.to(device))
            pred[name] = dict(pred=measure.pr.encode(logits.argmax(1)),
                              **values(measure.rgb_metrics(f["pixel"],x["pixel"])))
            if name=="final":
                for amount in (.25,.5,1.):
                    shifted = logits+amount*(logits-z)
                    if amount==.5:
                        actual = net.backbone.fc(f["deep"]+amount*(f["deep"]-a["deep"]))
                        torch.testing.assert_close(actual,shifted,atol=2.e-5,rtol=1.e-4)
                    pred[f"feature{amount}"] = dict(pred=measure.pr.encode(shifted.argmax(1)))
                if route!="clean":
                    eligible = (clean_logits.argmax(1)==labels)&(z.argmax(1)!=labels)
                    miss = eligible & (logits.argmax(1)!=labels)
                    short, long = d.ray(z,logits,labels)
                    assert not (miss&short&long).any()
                    pred[name]["ray"] = "".join("s" if b else "l" if c else "x" if e else "-"
                                                for b,c,e in zip((short&miss).tolist(),(long&miss).tolist(),miss.tolist()))
            if route!="clean" and name!="raw":
                for space in f:
                    score = d.vectors(x[space],a[space],f[space])
                    score["valid"] &= nz
                    stats[name+"/"+space] = values(score)
                    if last is not None and name in ("step05","step10","step15","final"):
                        inc = d.vectors(x[space],last[space],f[space])
                        inc["valid"] &= nz
                        stats["inc_"+name+"/"+space] = values(inc)
            last = f
        decisions[route], geometry[route] = pred, stats
    return dict(decisions=decisions,geometry=geometry)


@torch.no_grad()
def run(cfg,device,policy):
    started = time.monotonic()
    test = p.samples(cfg,"test")
    net, _ = p.classifier(cfg,test,device)
    meta = p.read(TEMP/"views.json")
    if meta["policy"]!=policy or meta["test"]!=test.stamp() or meta["reader"]!=cfg["classifier"]["sha256"]:
        raise ValueError("Input mismatch")
    records = {}
    previous = p.read(p.DOC/"levels/results/decisions.json")
    for tag, digest in meta["stages"].items():
        path = TEMP/(tag+".pt")
        if digest!=file_hash(path):
            raise ValueError("Unexpected views")
        model, level, draw = tag.split("_")
        data = torch.load(path,weights_only=True,map_location="cpu")
        field = ev.readout.fields(test.clean,201010 if draw=="test" else 206010,48,device)
        rec = evaluate(net,test,data,device,field)
        if model=="mirror":
            archived = previous[f"ddim_{int(level):03}_{draw}"]["routes"]
            for route, pred in rec["decisions"].items():
                for method, old in (("raw","raw"),("first","first"),("final","ddim")):
                    assert pred[method]["pred"]==archived[route]["pred"][old]
        records[tag] = rec
        print(tag,round(time.monotonic()-started,1),flush=True)
    path = OUT/"paired.json.gz"
    path.write_bytes(gzip.compress(json.dumps(records,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    atomic_json(OUT/"protocol.json",dict(views=meta,seconds=time.monotonic()-started,
                code=p.code(__file__,d.__file__,measure.__file__),paired=file_hash(path),
                peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = fit.config()
    seed_everything(cfg["cifar_readout"]["attack_seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        run(cfg, p.only_device(), dict(**arithmetic, attention="math"))
