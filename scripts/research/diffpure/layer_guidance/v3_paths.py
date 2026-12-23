"""Audit three vector-Jacobian products at the same differentiable operating point."""
import sys
import time

import torch

from experiment import (atomic_json, gpu_memory, json_hash, load, paths, read, source, write_rows)
from v3_cache import DEST, OUT, setup
from v3_common import build, gr, rows_for
from advpur.research.diffpure.aspect_discrimination.features import margin
from advpur.research.diffpure.aspect_discrimination.chain import ddim
import adaptive
from improve_bank import OUT as OLD


def separate(x,z,out,w,base,y):
    image = gr.blend(z,out,w)
    logit = base(image)
    risk = margin(logit,y).sum()
    upstream = torch.autograd.grad(risk,image,retain_graph=True)[0].detach()
    d = out-z
    def backward(node):
        return torch.autograd.grad((upstream*node).sum(),x,retain_graph=True)[0].flatten(1)
    vz = backward(z)
    vw = backward(d.detach()*w[:,None,None,None])
    total = torch.autograd.grad(risk,x,retain_graph=True)[0].flatten(1)
    # Compute direction derivative independently to catch missing inner-gradient paths.
    vd = backward(d*w.detach()[:,None,None,None])
    parts = dict(z=vz,d=vd,w=vw,whole=total)
    diff = (vz+vd+vw-total).norm(dim=1)/total.norm(dim=1).clamp_min(1e-10)
    if diff.max()>.005 or not torch.isfinite(diff).all():
        raise ValueError(f"VJP reconstruction error {diff.tolist()}")
    metrics = dict(reconstruction=diff,prediction=logit.argmax(1),weight=w)
    for k,t in parts.items():
        metrics[k] = t.norm(dim=1)
    for a,b in (("z","d"),("z","w"),("d","w")):
        metrics[a+b] = (gr.unit(parts[a])*gr.unit(parts[b])).sum(1)
    return {k:v.detach() for k,v in metrics.items()}


def run(device):
    setup(device)
    spec = source()
    net,_,_ = build(spec,device,False)
    pur = paths.purifier(spec,device)
    cfg = read(OLD/"seventh.json")
    prev = read(OLD/"direct.json")["previous"]
    data,ids = adaptive.cohort(spec,len(prev["ids"]))
    if ids!=prev["ids"] or json_hash(spec)!=prev["source"]:
        raise ValueError("Invalid old set")
    rows = []
    start = time.monotonic()
    for j in range(0,len(ids),prev["batch"]):
        rec = load(OLD/"seventh"/f"{j:03d}.pt",[json_hash(cfg),j])
        sl = slice(j,j+prev["batch"])
        if rec["ids"]!=ids[sl] or not torch.equal(data["y"][sl],rec["y"]):
            raise ValueError("Misaligned input")
        y = data["y"][sl].to(device)
        for route,batch in (("clean",data["raw"][sl]),("seventh",rec["adv"])):
            x = batch.to(device).detach().requires_grad_()
            torch.manual_seed(prev["decision"]+j)
            z = ddim(pur,x,torch.randn_like(x))
            _,_,p,w = net.reference(x)
            out = net.direction(x,z)
            metrics = separate(x,z,out,w,net.base,y)
            metrics.update(label=y,bank=p.argmax(1),ddim=net.base(z.detach()).argmax(1),
                           continuous=net.base(out.detach()).argmax(1))
            rows.extend(rows_for(ids[sl],route,metrics))
            del x,z,p,w,out,metrics
        print(j,gpu_memory(device),flush=True)
    write_rows(DEST/"paths.csv",rows)
    atomic_json(DEST/"paths.json",dict(cohort=json_hash(ids),draws=1,peak=gpu_memory(device),
                                      seconds=time.monotonic()-start))


if __name__=="__main__":
    run(sys.argv[1])
