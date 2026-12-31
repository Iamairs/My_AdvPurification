"""Development observations kept separate from evaluation IDs."""

import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.paired_displacement import datasets as ds, model


@torch.no_grad()
def pilot(dataset, device):
    cfg, make, reader, meta = ds.prepare(dataset, device, True)
    clean, adv, truth, ids = ds.development(dataset, cfg)
    z = ds.readout.fields(clean, 450701, 48, device)
    start = time.monotonic()
    for level in ((40, 100, 180) if dataset == "mstar" else (40, 70, 100)):
        pur = make(level)
        rows = {}
        for route, x in (("clean", clean), ("adv", adv)):
            for sign in (1, -1):
                pairs = [
                    model.trace(pur, a.to(device), sign * b.to(device))
                    for a, b in zip(x.split(20), z.split(20), strict=True)
                ]
                rows[route, sign] = [torch.cat([pair[i].cpu() for pair in pairs]) for i in (0, 1)]
        ds.resources.save_tensor(
            ds.TEMP / f"{dataset}_{level}.pt",
            dict(rows=rows, clean=clean, adv=adv, truth=truth, ids=ids, noise=z, meta=meta),
        )
        print(dataset, level, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(450701)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for name in ("mstar", "cifar10"):
            pilot(name, ds.cp.only_device())
