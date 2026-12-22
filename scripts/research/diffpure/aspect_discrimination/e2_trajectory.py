"""Replay the 20 DDIM clean estimates and check every endpoint against its sealed cache."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import torch

from paths import BASE, DOC, OUT, classifier, file_hash, init, json_hash, purifier, source, split, write_once
from data import batches, gpu_memory, load, save, since, valid, write_rows
from advpur.research.diffpure.aspect_discrimination.chain import ddim
from advpur.research.diffpure.aspect_discrimination.features import encode, unit, class_prototypes


def replay(pur, v, noise):
    frames, ticks = [], []
    native = pur.process.p_mean_variance

    def tap(*args, **kwargs):
        state = native(*args, **kwargs)
        frames.append((state["pred_xstart"]+1)*.5)
        ticks.append(args[2][0])
        return state

    with patch.object(pur.process, "p_mean_variance", tap):
        z = ddim(pur, v, noise)
    if len(frames)!=20:
        raise ValueError("Missing time steps")
    torch.testing.assert_close(frames[-1], z, atol=1e-6, rtol=0)
    return torch.cat(frames), torch.stack(ticks).tolist(), z


@torch.no_grad()
def run(device):
    init(device,.15)
    spec = source()
    pur,net = purifier(spec,device), classifier(spec,device)
    train = split(spec,"train")
    x,y,_ = zip(*(train[i] for i in range(len(train))))
    centers = class_prototypes(torch.cat([encode(net,v.to(device))[0][-1]
                               for v in torch.stack(x).split(64)]),torch.tensor(y,device=device))
    folder = OUT/"trajectory"
    meta = dict(source=json_hash(spec),script=file_hash(Path(__file__)),seed=772)
    write_once(folder/"protocol.json",meta)
    key = json_hash(meta)
    rng = torch.Generator(device=device).manual_seed(772)
    start = time.monotonic()
    b,t = train.classes.index("BMP2"),train.classes.index("T72")
    parts = []
    for j, batch in enumerate(batches(BASE,spec,"test")):
        n = len(batch["ids"])
        noise = torch.randn((n,1,128,128),device=device,generator=rng)
        path = folder/f"{j:04d}.pt"
        if valid(path,[key,j]):
            result = load(path,[key,j])
        else:
            result = dict(ids=batch["ids"],y=batch["labels"],views={})
            for name,v in batch["views"].items():
                frames,ticks,z = replay(pur,v["x"].to(device),noise)
                err = float((z.cpu()-v["z"]).abs().max())
                if err>1e-5:
                    raise ValueError(f"Replayed endpoint differs: {err}")
                pairs = [encode(net,chunk) for chunk in frames.split(64)]
                logits = torch.cat([p[1] for p in pairs])
                scores = unit(torch.cat([p[0][-1] for p in pairs])) @ centers.T
                if not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
                    raise ValueError("Non-finite decision")
                result["views"][name] = dict(
                    pred=logits.argmax(1).view(20,n).cpu(),gap=(logits[:,b]-logits[:,t]).view(20,n).cpu(),
                    feature=(scores[:,b]-scores[:,t]).view(20,n).cpu(),err=err)
                result["ticks"] = ticks
            save(path,result,[key,j])
        if result["ids"]!=batch["ids"] or not torch.equal(result["y"],batch["labels"]):
            raise ValueError("Incorrect cached IDs")
        parts.append(result)
        if j%20==0:
            print(j,since(start),gpu_memory(device))
    y = torch.cat([a["y"] for a in parts])
    summary, paths = [], []
    for name in parts[0]["views"]:
        pred,gap,feature = [torch.cat([a["views"][name][k] for a in parts],1) for k in ("pred","gap","feature")]
        max_diff = max(a["views"][name]["err"] for a in parts)
        print(name,len(y),"max_error",max_diff)
        for label,mask in (("all",y>=0),("BMP2",y==b),("T72",y==t)):
            for k, tick in enumerate(parts[0]["ticks"]):
                summary.append(dict(route=name,subset=label,step=k+1,t=tick,n=int(mask.sum()),
                           correct=int((pred[k,mask]==y[mask]).sum()),t72=int((pred[k,mask]==t).sum()),
                           bmp=int((pred[k,mask]==b).sum()),max_error=max_diff,
                           gap=float(gap[k,mask].mean()),feature_gap=float(feature[k,mask].mean())))
        for i,sid in enumerate(spec["ids"]["test"]):
            ok = (pred[:,i]==y[i])
            paths.append(dict(sample=sid,route=name,label=int(y[i]),final=int(pred[-1,i]),
                              ever=int(ok.any()),times=int(ok.sum()),all_t72=int((pred[:,i]==t).all()),
                              trajectory="".join(str(a) for a in pred[:,i].tolist())))
    write_rows(DOC/"trajectory.csv",summary)
    write_rows(DOC/"trajectory_images.csv",paths)
    print("finished",since(start),gpu_memory(device))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    run(p.parse_args().device)
