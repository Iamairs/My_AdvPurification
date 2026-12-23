"""Select the shallow reference on validation only, then freeze it for all downstream tests."""
from pathlib import Path
import time

import torch

from experiment import (DOC, ROOT, atomic_json, dev_data, evaluation, file_hash, init, json_hash,
                        load, read, save, source, write_rows)
from margin_train import trained
from template_bank import ROOT as BANKS, protocol
from advpur.research.diffpure import continuous_guidance as cg
from advpur.research.diffpure.aspect_discrimination import templates as t, margin_fit

DEST = DOC.parent/"v2"/"results"
OUT = ROOT/"v2"
STEPS = (60,150,300)


def evaluate(weights,d):
    pixels = t.to_pixels(d["raw"],48)
    s,gaps,_ = t.integer_margins(pixels,d["y"],weights,(8,))
    pred = s.argmax(1)
    ok = t.certified(gaps[8])
    if (ok & (pred!=d["y"])).any():
        raise ValueError("Invalid bound")
    return pred,ok


def optimize(tr,pack):
    bins = pack["weights"].shape[1]
    anchor = margin_fit.normalize(pack["weights"].flatten(0,1).float()/t.SCALE)
    params = torch.nn.Parameter(anchor.clone())
    opt = torch.optim.Adam([params],lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(STEPS),eta_min=.00005)
    x,y = t.crop(tr["raw"],48),tr["y"]
    idx = y*bins+pack["membership"]
    results = {}
    start = time.monotonic()
    for i in range(1,max(STEPS)+1):
        w = margin_fit.normalize(params)
        loss,gap = cg.train_loss(x,y,w,anchor,idx,bins)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(params.grad).all():
            raise ValueError("Invalid training gradient")
        opt.step()
        sched.step()
        if i%30==0:
            print(i,round(loss.item(),5),int((gap>0).sum()),round(time.monotonic()-start,1),flush=True)
        if i in STEPS:
            results[f"dynamic{i}"] = t.quantize(margin_fit.normalize(params.detach())).view_as(pack["weights"])
    return results


def restore_selected(spec):
    meta = read(DEST/"selection.json")
    if meta["source"]!=json_hash(spec) or meta["hash"]!=file_hash(OUT/"banks.pt"):
        raise ValueError("Unmatched banks")
    return load(OUT/"banks.pt",meta["config"]),meta["selected"]


def run():
    init("cpu",.1)
    spec = source()
    tr,val = (dev_data(spec,k) for k in ("train","val"))
    pack = load(BANKS/"angle.pt",[json_hash(protocol(spec)),"angle"])
    config = dict(source=json_hash(spec),steps=list(STEPS),lr=.001,floor=.00005,
                  recipe="full batch, Adam, cosine, eps 8/255, softplus gap .30, prior .12",
                  train=json_hash(tr["ids"]),val=json_hash(val["ids"]),module=file_hash(Path(cg.__file__)))
    banks = dict(original=pack["weights"],assigned=trained(spec,"angle",8))
    banks.update(optimize(tr,pack))
    valrows = []
    for name,w in banks.items():
        pred,safe = evaluate(w,val)
        row = dict(name=name,n=len(pred),clean=int((pred==val["y"]).sum()),lower=int(safe.sum()))
        valrows.append(row)
        print(row,flush=True)
    choice = max(valrows,key=lambda r:(r["lower"],r["clean"]))["name"]
    save(OUT/"banks.pt",banks,config)
    write_rows(DEST/"validation.csv",valrows)
    atomic_json(DEST/"selection.json",dict(source=json_hash(spec),config=config,selected=choice,
                                          hash=file_hash(OUT/"banks.pt")))
    print("Selected",choice,flush=True)
    test = evaluation(spec)
    rows,details = [],[]
    for name in dict.fromkeys(["original","assigned",choice]):
        w = banks[name]
        pred,ok = evaluate(w,test)
        net = t.TemplateClassifier(w)
        pgd,aa = [net(test[k]).argmax(1) for k in ("raw_pgd","raw_aa")]
        if (ok & ((pgd!=test["y"]) | (aa!=test["y"]))).any():
            raise ValueError("Bound witness changed")
        row = dict(name=name,n=len(pred),clean=int((pred==test["y"]).sum()),lower=int(ok.sum()),
                   pgd=int((pgd==test["y"]).sum()),aa=int((aa==test["y"]).sum()))
        rows.append(row)
        for i,sid in enumerate(test["ids"]):
            details.append(dict(name=name,sample=sid,label=int(test["y"][i]),clean=int(pred[i]),
                                lower=int(ok[i]),pgd=int(pgd[i]),aa=int(aa[i])))
        print(row)
    write_rows(DEST/"banks.csv",rows)
    write_rows(DEST/"bank_images.csv",details)


if __name__=="__main__":
    run()
