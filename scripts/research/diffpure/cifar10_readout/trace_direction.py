"""Recreate the original paired views without the readout or any label feedback."""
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

from advpur.research.diffpure.mstar_linear.resources import save_tensor

PLAN = {"mirror": (180, 100, 40), "shared": (180,)}
OUT = p.DOC/"direction"
TEMP = p.ROOT/"tmp/cifar_direction"


def trace(pur, x, z):
    t = torch.full((len(x),),pur.noise_steps-1,device=x.device,dtype=torch.long)
    initial = pur.process.q_sample(2*x-1,t,noise=z)
    saved = {}
    count = 0

    def tap(pred):
        nonlocal count
        count += 1
        if count in (1,5,10,15,20):
            saved[count] = ((pred+1)*.5).clamp(0,1)
        return pred

    final = ((pur._reverse(initial,denoised_fn=tap)+1)*.5).clamp(0,1)
    if count!=20 or not torch.equal(saved[20],final):
        raise ValueError("Not a full matched DDIM-20")
    saved[0] = x
    saved[-1] = chain.estimate(pur.process,pur.noise_model,x,torch.zeros_like(x),0,10)
    return saved


@torch.no_grad()
def run(cfg, device, policy):
    started = time.monotonic()
    test = p.samples(cfg,"test")
    net, info = p.classifier(cfg,test,device)
    data, records = ev.fixed_inputs(cfg,net,test,device)
    z = ev.fields(cfg,test,device)
    previous = p.read(p.DOC/"levels/results/decisions.json")
    meta = dict(ids=test.ids,test=test.stamp(),labels=measure.pr.encode(test.labels),raw=records,
                reader=info["sha256"],inputs=cfg["cifar_levels"]["cached_sha256"],
                fields={k:ev.tensor_digest([v]) for k,v in z.items()},policy=policy,models={},
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),stages={},
                code=p.code(__file__,chain.__file__,ev.__file__,prior.__file__,p.__file__))
    print("input and fields verified", flush=True)
    for name, levels in PLAN.items():
        train = p.samples(cfg,"train") if name=="shared" else None
        master, weight = prior.load_prior(cfg,train,name,device)
        meta["models"][name] = weight
        for level in levels:
            pur = master if level==180 else chain.samplers(cfg,master,level)[0]
            for draw in z:
                tag = f"{name}_{level}_{draw}"
                path = TEMP/(tag+".pt")
                expected = previous[f"ddim_{level:03}_{draw}"]["routes"]
                stamp = dict(weights=weight["sha256"],field=meta["fields"][draw],tag=tag,
                             code=meta["code"],inputs=meta["inputs"],test=test.stamp())
                if path.exists() and path.with_suffix(".json").exists():
                    index = p.read(path.with_suffix(".json"))
                    if index["identity"]!=stamp or index["digest"]!=file_hash(path):
                        raise ValueError("Stale view file")
                else:
                    output = {}
                    for route, images in data.items():
                        pieces = [trace(pur,images[s].to(device),z[draw][s].to(device))
                                  for s in observation.slices(len(images),100)]
                        current = {i:torch.cat([v[i].cpu() for v in pieces]) for i in pieces[0]}
                        for i,method in [(0,"raw"),(1,"first"),(20,"ddim")]:
                            pred = torch.cat([net(x.to(device)).argmax(1).cpu() for x in current[i].split(100)])
                            if name=="mirror" and measure.pr.encode(pred)!=expected[route]["pred"][method]:
                                raise ValueError(f"Unmatched historical predictions {tag}/{route}/{i}")
                        output[route] = current
                    index = dict(identity=stamp,digest=save_tensor(path, output))
                    atomic_json(path.with_suffix(".json"),index)
                meta["stages"][tag] = index["digest"]
                print(tag, round(time.monotonic()-started,1),"s",torch.cuda.max_memory_allocated()//2**20,"MiB",flush=True)
    atomic_json(TEMP/"views.json",dict(**meta,seconds=time.monotonic()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = fit.config()
    seed_everything(cfg["cifar_readout"]["attack_seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        run(cfg, p.only_device(), dict(**arithmetic, attention="math"))
