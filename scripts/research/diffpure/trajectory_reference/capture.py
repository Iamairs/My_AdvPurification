"""One unchanged trajectory per observation. Store only channel statistics, deep vectors and endpoint."""
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"aspect_discrimination"))
import paths
from paths import atomic_json, file_hash, init, json_hash, read, source
from data import dev_data, evaluation, gpu_memory, load, save, valid, write_rows
from advpur.research.diffpure import trajectory_reference as tr
from advpur.research.diffpure.aspect_discrimination.chain import ddim

OUT = paths.ROOT/"outputs/diffpure/diagnostics/trajectory_reference_20261223"
DOC = paths.ROOT/"docs/research/diffpure/trajectory_reference/results"
BS = 48
SEEDS = dict(train=80000,val=90000,test=100000,shift=110000,repeat=120000,vv=130000)


def data_for(spec,split):
    if split in ("train","val"):
        return dev_data(spec,split)
    if split=="vv":
        from cross_vehicle import get_vv
        return get_vv(spec)[0]
    return evaluation(spec)


def cfg(spec,split,ids):
    return dict(source=json_hash(spec),split=split,ids=json_hash(ids),n=len(ids),seed=SEEDS[split],
                bs=BS,code=file_hash(Path(__file__)),module=file_hash(Path(tr.__file__)))


def shift(x,dy,dx):
    pad = max(abs(dy),abs(dx))
    h,w = x.shape[2:]
    return torch.nn.functional.pad(x,(pad,)*4,mode="reflect")[:,:,pad-dy:pad-dy+h,pad-dx:pad-dx+w]


def inputs(d,split):
    if split=="val":
        return {"clean":d["raw"],"pgd":d["raw_current"]}
    if split=="train":
        return {"clean":d["raw"]}
    if split=="shift":
        return {f"shift{r}":shift(d["raw"],r,-r) for r in (2,4,8)}
    if split in ("vv","repeat"):
        return dict(clean=d["raw"],pgd=d["raw_pgd"])
    return dict(clean=d["raw"],pgd=d["raw_pgd"],aa=d["raw_aa"])


def setup(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device,.32)
    DOC.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)


@torch.no_grad()
def run(device,splits):
    setup(device)
    spec = source()
    net,pur = paths.classifier(spec,device),paths.purifier(spec,device)
    for split in splits:
        start = time.perf_counter()
        d = data_for(spec,split)
        meta = cfg(spec,split,d["ids"])
        folder = OUT/split
        paths.write_once(folder/"protocol.json",meta)
        for route,batch in inputs(d,split).items():
            for j in range(0,len(batch),BS):
                path = folder/route/f"{j:04d}.pt"
                key = [json_hash(meta),route,j]
                if valid(path,key):
                    continue
                sl = slice(j,j+BS)
                x = batch[sl].to(device)
                torch.manual_seed(meta["seed"]+j)
                noise = torch.randn_like(x)
                states = tr.trajectory(pur,x,noise)
                if j==0:
                    torch.testing.assert_close(states[-1],ddim(pur,x,noise),rtol=0,atol=0)
                response = [tr.responses(net,v) for v in (x,*states)]
                stats,deep = (torch.stack(v,1) for v in zip(*response))
                if not torch.isfinite(stats).all() or not torch.isfinite(deep).all():
                    raise ValueError("Nonfinite feature")
                save(path,dict(ids=d["ids"][sl],y=d["y"][sl],stats=stats.cpu(),deep=deep.cpu(),
                               z=states[-1].cpu()),key)
                if j%(BS*10)==0:
                    print(split,route,j,round(time.perf_counter()-start,1),gpu_memory(device),flush=True)
        record = dict(config=meta,seconds=round(time.perf_counter()-start,2),peak=gpu_memory(device),
                      device=device,torch=str(torch.__version__))
        atomic_json(folder/"complete.json",record)
        atomic_json(DOC/(split+".json"),record)
        print(split,"done",record,flush=True)


def fetch(spec,split,route):
    folder = OUT/split
    meta = read(folder/"protocol.json")
    if read(folder/"complete.json")["config"]!=meta:
        raise ValueError("Incomplete trajectory collection")
    parts = [load(folder/route/f"{j:04d}.pt",[json_hash(meta),route,j]) for j in range(0,meta["n"],BS)]
    ids = [s for p in parts for s in p["ids"]]
    if cfg(spec,split,ids)!=meta or len(set(ids))!=len(ids):
        raise ValueError("Changed inputs or code")
    return dict(ids=ids,**{k:torch.cat([p[k] for p in parts]) for k in ("stats","deep","y","z")})


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2:])
