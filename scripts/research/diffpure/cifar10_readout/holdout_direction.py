"""Disjoint ID check using only the existing audited 100-step PGD archive."""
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

from advpur.research.diffpure.cifar10_readout import inputs
from trace_direction import OUT, trace
from score_direction import evaluate


def holdout(cfg):
    first = p.samples(cfg,"test")
    extended = p.samples(dict(cfg,cifar_readout=dict(cfg["cifar_readout"],test_count=400)),"test")
    assert extended.ids[:200]==first.ids and not set(extended.digests[200:])&set(first.digests)
    return p.Samples(extended.clean[200:],extended.labels[200:],extended.ids[200:],
                     extended.indices[200:],extended.fingerprint,extended.digests[200:])


@torch.no_grad()
def run(cfg,device,policy):
    start = time.monotonic()
    test = holdout(cfg)
    data, expected, recipe = inputs.archived(cfg,test)
    data = dict(clean=test.clean,**data)
    net,info = p.classifier(cfg,test,device)
    for key,images in data.items():
        pred = torch.cat([net(x.to(device)).argmax(1).cpu() for x in images.split(100)])
        if not torch.equal(pred,expected[key]):
            raise ValueError("Changed input predictions")
    master, weight = prior.load_prior(cfg,None,"mirror",device)
    z, random = [ev.readout.fields(test.clean,seed,48,device) for seed in (211010,212010)]
    records = {}
    for level in (40,100,180):
        pur = master if level==180 else chain.samplers(cfg,master,level)[0]
        pairs = {}
        for key,images in data.items():
            chunks = [trace(pur,images[s].to(device),z[s].to(device)) for s in observation.slices(200,100)]
            pairs[key] = {k:torch.cat([part[k].cpu() for part in chunks]) for k in chunks[0]}
        records[f"mirror_{level}_extra"] = evaluate(net,test,pairs,device,random)
        print(level,round(time.monotonic()-start,1),flush=True)
    path = OUT/"extra.json.gz"
    path.write_bytes(gzip.compress(json.dumps(records,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    atomic_json(OUT/"extra_protocol.json",dict(ids=test.ids,test=test.stamp(),reader=info["sha256"],model=weight["sha256"],
        inputs={k:inputs.check(v,test.clean) for k,v in data.items()},config=recipe,policy=policy,seeds=[211010,212010],
        code=p.code(__file__,inputs.__file__,evaluate.__wrapped__.__code__.co_filename,trace.__code__.co_filename),
        seconds=time.monotonic()-start,paired=file_hash(path),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = fit.config()
    seed_everything(cfg["cifar_readout"]["attack_seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        run(cfg, p.only_device(), dict(**arithmetic, attention="math"))
