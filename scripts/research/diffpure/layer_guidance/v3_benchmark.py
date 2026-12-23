"""Latency and directional-derivative checks on a locked old regression batch."""
import sys
import time
from pathlib import Path

import torch

from experiment import atomic_json, evaluation, file_hash, gpu_memory, source, write_rows
from v3_chain import DEST, cohort, models, setup
from advpur.research.diffpure.aspect_discrimination.features import margin


def run(device):
    setup(device)
    spec = source()
    ids = cohort("smoke")
    d = evaluation(spec)
    ix = [d["ids"].index(s) for s in ids]
    x = d["raw"][ix].to(device)
    y = d["y"][ix].to(device)
    nets = models(device,spec)
    timings, derivatives = [],[]
    for name in ("bank","ddim","continuous","shrink","learned","risk","fusion","calibrated"):
        model = nets[name]
        for bs in (1,4):
            with torch.no_grad():
                samples = []
                torch.cuda.reset_peak_memory_stats(device)
                for i in range(7):
                    torch.manual_seed(261153+i)
                    torch.cuda.synchronize(device)
                    start = time.monotonic()
                    scores = model(x[:bs])
                    torch.cuda.synchronize(device)
                    if i>=2:
                        samples.append((time.monotonic()-start)*1000)
                    if not torch.isfinite(scores).all():
                        raise ValueError("Nonfinite score")
                timings.append(dict(method=name,batch=bs,draws=1,median_ms=sorted(samples)[2],
                    per_image_ms=sorted(samples)[2]/bs,peak_reserved=gpu_memory(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device)/2**20))
        if name not in ("learned","shrink","fusion","bank"):
            continue
        seed = 261140
        torch.manual_seed(seed)
        state = x.detach().requires_grad_()
        scores = model(state)
        g = torch.autograd.grad(margin(scores,y).sum(),state)[0]
        torch.manual_seed(seed)
        with torch.no_grad():
            torch.testing.assert_close(model(x),scores,atol=1e-5,rtol=1e-5)
            direction = g.sign()*((x>.01)&(x<.99))
            tangent = (g*direction).flatten(1).sum(1)
            for h in (.00001,.0001,.001):
                diff = []
                for sign in (-1,1):
                    torch.manual_seed(seed)
                    diff.append(margin(model(x+sign*h*direction),y))
                slope = (diff[1]-diff[0])/(2*h)
                for i,sid in enumerate(ids):
                    derivatives.append(dict(sample=sid,method=name,h=h,pred=float(tangent[i]),
                               fd=float(slope[i]),relative=float((slope[i]-tangent[i]).abs()/tangent[i].abs().clamp_min(1e-10))))
    write_rows(DEST/"latency.csv",timings)
    write_rows(DEST/"finite_difference.csv",derivatives)
    atomic_json(DEST/"benchmark.json",dict(code=file_hash(Path(__file__)),device=device,
                gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),ids=ids))
    print("latency and gradients done",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
