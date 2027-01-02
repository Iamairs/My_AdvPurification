"""Check the true classifier-input graph on validation data. No attack or performance metric."""
from __future__ import annotations

import argparse
import gc
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.artifacts import atomic_json
from advpur.common.data import make_dataset
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.aaopt_puriflow import protocol as p, transfer
from scripts.research.aaopt_puriflow.purify import load_reader


def run(ds, device):
    pipe = p.Pipeline(ds, device)
    reader, _, sha = load_reader(ds, device)
    x, _, uid = make_dataset(p.r.configuration(ds), "val", full=True)[0]
    if not uid.startswith("val/"):
        raise ValueError("Gradient check must use a validation image")
    records = {}
    for method in ("puriflow", "puriflow_iosd", "aaopt", "aaopt_paper", "aaopt_fixed", "aaopt_paper_fixed"):
        key, _ = transfer.build(pipe, method)
        torch.cuda.reset_peak_memory_stats(device)
        inp = x[None].to(device).requires_grad_()
        with torch.no_grad():
            reference = pipe(key, inp.detach(), 1).clamp(0, 1)
        result = pipe(key, inp, 1).clamp(0, 1)
        max_abs = float((reference-result.detach()).abs().max())
        if max_abs > 5e-5:
            raise ValueError(f"{method} changed under gradient recording: {max_abs}")
        # Label-independent diagnostics; do not generate observations for the study.
        energy = reader(result).square().mean()
        grad, = torch.autograd.grad(energy, inp)
        if grad.shape != inp.shape or not grad.isfinite().all() or not (grad.abs().sum() > 0):
            raise ValueError(f"Broken input gradient in {method}")
        records[method] = dict(forward_max_abs=max_abs, grad_l2=float(grad.norm()),
                               peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        print(ds, method, records[method], flush=True)
        del energy, grad, result, inp, reference
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(p.DOC / ds / "gradients.json", dict(dataset=ds, reader=sha, val_id=uid, methods=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    args = parser.parse_args()
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(args.dataset, p.r.rgb.only_device())
