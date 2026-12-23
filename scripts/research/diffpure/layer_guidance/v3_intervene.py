"""E1. Matched endpoint interventions, including clean counterfactuals for attribution only."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment import dev_data, evaluation, source, gpu_memory, file_hash, atomic_json, write_rows
from v3_cache import DEST, setup
from v3_common import build, gr, rows_for
from advpur.research.diffpure.aspect_discrimination.features import margin
from improve_witness import witnesses, restore_selected
from improve_audit import index


@torch.no_grad()
def analyze(net,mobile,x,z,y,clean,other,seed):
    torch.manual_seed(seed)
    _,_,p,w = net.reference(x)
    _,_,q,u = net.reference(other)
    _,_,true_ref,_ = net.reference(clean)
    out = net.direction(x,z)
    d = out-z
    scale = gr.rms(d)
    hard = gr.blend(z,out,w)
    with torch.enable_grad():
        state = z.detach().requires_grad_()
        original = net.base(state)
        g = torch.autograd.grad(margin(original,y).sum(),state)[0]
    correct = torch.nn.functional.one_hot(y,10).bool()
    rival = original.masked_fill(correct,-torch.inf).argmax(1)
    images = dict(ddim=z,continuous=out,shrink=hard,quarter=z+.25*d,half=z+.5*d,
                  three=z+.75*d,swap_weight=gr.blend(z,out,u),
                  clean_target=gr.blend(z,net.direction(x,z,prob=true_ref),w))
    for k in ("ce","feature","local","random","reverse"):
        if k=="random":
            v = torch.randn_like(d)*scale[:,None,None,None]
        elif k=="reverse":
            v = -d
        else:
            v = net.direction(x,z,k)-z
        images[k] = gr.match_energy(z,v,scale)
    result = dict(label=y,bank=p.argmax(1),other_bank=q.argmax(1),weight=w,other_weight=u,
                  margin=margin(original,y),rms=255*scale)
    clean_f = gr.unit(gr.encode(net.base,clean)[0][-1])
    for k,img in images.items():
        h,logit = gr.encode(net.base,img)
        result[k] = logit.argmax(1)
        if k in ("shrink","continuous","ddim","ce","feature","local","reverse","random"):
            result[k+"_mobile"] = mobile(img).argmax(1)
            result[k+"_cos"] = (gr.unit(h[-1])*clean_f).sum(1)
            if k!="ddim":
                result[k+"_predicted"] = (g*(img-z)).flatten(1).sum(1)
                result[k+"_actual"] = margin(logit,y)-result["margin"]
                result[k+"_switch"] = logit.masked_fill(correct,-torch.inf).argmax(1)!=rival
    return result,list(images)


def summarize(rows,methods,route):
    col = lambda k: np.asarray([r[k] for r in rows])
    out = []
    for k in methods:
        hit = col(k)==col("label")
        before = col("ddim")==col("label")
        r = dict(route=route,method=k,n=len(rows),correct=int(hit.sum()),
                 saved=int((hit & ~before).sum()),harmed=int((~hit & before).sum()),
                 mobile="",cos="",same_sign="",mean_change="",mae="",rival_switch="")
        if k+"_cos" in rows[0]:
            r.update(mobile=int((col(k+"_mobile")==col("label")).sum()),cos=col(k+"_cos").mean())
        if k+"_actual" in rows[0]:
            a,b = col(k+"_actual"),col(k+"_predicted")
            r.update(same_sign=np.mean(np.sign(a)==np.sign(b)),mae=np.abs(a-b).mean(),
                     mean_change=a.mean(),rival_switch=int(col(k+"_switch").sum()))
        out.append(r)
    return out


def run(device,stage):
    setup(device)
    spec = source()
    net,mobile,_ = build(spec,device)
    start = time.monotonic()
    rows,summary = [],[]
    if stage=="val":
        data = dev_data(spec,"val")
        views = [("clean","raw","clean","raw_current"),("current","raw_current","current","raw"),
                 ("old","raw_old","old","raw")]
    else:
        data = evaluation(spec)
        banks,choice = restore_selected(spec)
        ids,adv,y = witnesses(data,choice,banks[choice])
        idx = [data["ids"].index(s) for s in ids]
        clean = data["raw"][idx]
        from improve_witness import SEED,BATCH
        from experiment import paths
        from advpur.research.diffpure.aspect_discrimination.chain import ddim
        pur = paths.purifier(spec,device)
        endpoints = []
        with torch.no_grad():
            for j in range(0,len(ids),BATCH):
                x = adv[j:j+BATCH].to(device)
                torch.manual_seed(SEED+j)
                endpoints.append(ddim(pur,x,torch.randn_like(x)).cpu())
        data = dict(ids=ids,y=y,raw=clean,adv=adv,z=torch.cat(endpoints))
        views = [("witness","adv","z","raw")]
        del pur
    for route,x,z,other in views:
        group = []
        for j in range(0,len(data["ids"]),16):
            sl = slice(j,j+16)
            parts = [data[k][sl].to(device) for k in (x,z,"y","raw",other)]
            fields,methods = analyze(net,mobile,*parts,630000+j)
            group.extend(rows_for(data["ids"][sl],route,fields))
        rows.extend(group)
        summary.extend(summarize(group,methods,route))
        print(route,{r["method"]:r["correct"] for r in summary if r["route"]==route},flush=True)
    if stage=="witness":
        prev = index(DEST.parents[1]/"v2/results/shrink_images.csv",["sample","route"])
        if any(int(prev[r["sample"],"witness"]["shrink"])!=r["shrink"] for r in rows):
            raise ValueError("Archived witness decision changed")
    write_rows(DEST/f"intervene_{stage}.csv",summary)
    write_rows(DEST/f"intervene_{stage}_images.csv",rows)
    atomic_json(DEST/f"intervene_{stage}.json",dict(device=device,peak=gpu_memory(device) if device!="cpu" else 0,
                seconds=time.monotonic()-start,source=file_hash(Path(__file__)),module=file_hash(Path(gr.__file__))))


if __name__=="__main__":
    run(*sys.argv[1:])
