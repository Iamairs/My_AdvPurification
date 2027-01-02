"""Verify a real attacked batch and measure the effect of a partial last batch with upstream code."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.mimicdiffusion import experiment as exp, resources as r, sampler, verify


@torch.no_grad()
def run(ds, device):
    study = r.load(ds, device)
    net, _, sha = r.prior(ds, device)
    data = exp.register(study, sha)
    eps = verify.Epsilon(net, study.shape[0])
    source = verify.upstream()(torch.nn.Identity(), eps, [999], [list(range(9,1000,10))],
                               "ddpm", False, device).eval()
    tests = [("pgd_8_255", 0)] + [(k, 192) for k in r.ROUTES]
    results = []
    public = exp.public_methods(ds)["public"]
    for route, start in tests:
        full = start == 0
        stop = 16 if full else 200
        sl = slice(start, stop)
        x = study.images[route][sl].to(device)
        spec = sampler.Guidance(reference_batch=len(x))
        own = sampler.MimicDiffusion(net, study.shape[1], study.shape[0], spec)
        seed = data["settings"]["seed"]+start
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            raw = source(x)
        replica = own(x, seed=seed, raw=True)
        torch.testing.assert_close(raw, replica, rtol=0, atol=2e-5)
        if printed.getvalue().count("the norm is") != 69:
            raise ValueError("Unexpected upstream window")
        stamp = exp.identity(data, "public", route, public, sha)
        saved = exp.cache.cached(exp.cache_path(ds, "public", route), stamp)
        actual = study.reader(raw.clamp(0,1)).argmax(1).cpu()
        if full:
            torch.testing.assert_close(saved["image"][sl], raw.clamp(0,1).cpu(), rtol=0, atol=0)
            torch.testing.assert_close(actual, saved["pred"][sl])
        correct = saved["pred"] == study.labels
        original = saved["pred"][sl]
        swapped = int(correct.sum()-correct[sl].sum()+(actual == study.labels[sl]).sum())
        item = dict(route=route, start=start, n=len(x), seed=seed, reference_batch=spec.reference_batch,
                    source=r.digest([raw]), replica=r.digest([replica]), max_error=float((raw-replica).abs().max()),
                    upstream=actual.tolist(), fixed=original.tolist(), changed=int((original != actual).sum()),
                    correct_fixed=int(correct.sum()), correct_actual=swapped,
                    difference_rmse=float(((saved["image"][sl]-raw.clamp(0,1).cpu()).square().flatten(1)
                                          .mean(1).sqrt()*255).mean()))
        print(ds, route, start, item["max_error"], item["changed"], item["correct_fixed"], swapped, flush=True)
        results.append(item)
    exp.bind(r.DOC / ds / "batch.json", dict(dataset=ds, prior=sha, reader=study.audit["sha256"],
                                             source=r.plan()["official"]["commit"], tests=results))


if __name__ == "__main__":
    torch.set_num_threads(3)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        device = r.rgb.only_device()
        for dataset in r.DATASETS:
            run(dataset, device)
