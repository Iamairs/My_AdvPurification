"""Run one GPU serially. All paired comparisons share input IDs, perturbations and random draws."""
from __future__ import annotations

import argparse
import gc
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from ...common.artifacts import atomic_json, file_hash
from ...common.evaluation.arithmetic import evaluation_arithmetic
from ..diffpure.mstar_linear.cross_attack import protocol as cache
from . import protocol as p

TRACE_KEYS = ("rmse", "prior_rms", "term_rms", "term_cos", "distance_to_input", "sigma",
              "radial_cos", "clean_cos", "learned_fraction")


def read_features(net, x):
    """Use only the original ResNet-18 with its normal input transform."""
    outputs = {}
    hooks = []
    for key in ("layer1", "layer4"):
        layer = getattr(net.backbone, key)
        def record(_, inputs, output, key=key):
            outputs[key] = output.flatten(1)
        hooks.append(layer.register_forward_hook(record))
    try:
        logits = net(x)
    finally:
        for h in hooks:
            h.remove()
    return logits, outputs


@torch.no_grad()
def metrics(study, image, target, original, labels):
    batch = p.base.score(study, image, target, original)
    _, reference = read_features(study.reader, target)
    logits, actual = read_features(study.reader, batch["image"])
    if not torch.equal(batch["pred"], logits.argmax(1)):
        raise ValueError("Hooks changed classifier decisions")
    for key in reference:
        a, b = reference[key], actual[key]
        batch[key + "_rel"] = (a-b).norm(dim=1) / a.norm(dim=1).clamp_min(1e-8)
        batch[key + "_cos"] = F.cosine_similarity(a, b)
    batch["ce"] = F.cross_entropy(logits, labels, reduction="none")
    return batch


def observe(trace, target, received, mode, table):
    """Post-update observations are disconnected from the image generator."""
    previous = 2*received - 1
    start, clean = previous, 2*target-1
    @torch.no_grad()
    def callback(index, state, prior, residual, sigma):
        nonlocal previous
        def rms(x):
            return x.square().flatten(1).mean(1).sqrt()
        image = ((state+1)/2).clamp(0, 1)
        # Compare the proposed descent vector to pre-update directions. No labels enter the loop.
        def align(a, b):
            return F.cosine_similarity(a.flatten(1), b.flatten(1))
        t = (torch.ones(len(state), device=state.device)*sigma*1000).long()
        alpha, beta = table[t].float().view(-1, 2, 1, 1, 1).unbind(1)
        zero = (alpha/beta)*(start-previous)
        if mode in ("paper", "zero_paper"):
            zero = -zero
        if mode == "prior":
            zero = torch.zeros_like(zero)
        fraction = rms(residual-zero)/rms(zero).clamp_min(1e-8) if index else rms(zero)
        trace.append(torch.stack([255*rms(image-target), rms(prior), rms(residual),
                                  F.cosine_similarity(prior.flatten(1), residual.flatten(1)),
                                  255*rms(image-received), sigma.float().expand(len(state)),
                                  align(-residual, previous-start), align(-residual, clean-previous),
                                  fraction], 1))
        previous = state.detach()
    return callback


def path_for(dataset, name, route):
    return p.root(dataset) / name / (route + ".pt")


def binding(study_record, name, route, provenance):
    return dict(p.identity(study_record, name, route, provenance), engine=p.r.rgb.code(__file__))


def compare_native(study, route, values):
    """The native path is recomputed; verify against a previously locked baseline if present."""
    path = p.base.cache_path(study.dataset, "diffpure", route)
    if not path.exists():
        return None
    data = p.r.sar.read_json(p.r.DOC / study.dataset / "cohort.json")
    old = cache.cached(path, p.base.identity(data, "diffpure", route, None, data["prior"]))
    delta = (old["image"]-values["image"]).abs()
    if not torch.equal(old["pred"], values["pred"]) or delta.max() > 2e-6:
        raise ValueError(f"Native DiffPure diverged for {route}, max={delta.max()}")
    return float(delta.max())


@torch.no_grad()
def apply(study, pipe, name, route, n, seed):
    ds, device = study.dataset, pipe.device
    bs = p.batch(p.METHODS[name])
    outputs, traces, seconds = [], [], []
    for offset in range(0, n, bs):
        sl = slice(offset, min(offset+bs, n))
        received = study.images[route][sl].to(device)
        trace = []
        handler = None
        if p.METHODS[name].stage == "aaopt":
            handler = observe(trace, study.images["clean"][sl].to(device), received,
                              p.METHODS[name].mode, pipe.nets[name].table)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        values = pipe(name, received, seed + offset, handler)
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter()-start)
        outputs.append(values.cpu())
        if trace:
            traces.append(torch.stack(trace, 1).cpu())
    raw = torch.cat(outputs)
    results = []
    for offset in range(0, n, 16):
        sl = slice(offset, min(offset+16, n))
        batch = metrics(study, raw[sl].to(device), study.images["clean"][sl].to(device),
                        study.images[route][sl].to(device), study.labels[sl].to(device))
        results.append({k: v.cpu() for k, v in batch.items()})
    payload = {k: torch.cat([b[k] for b in results]) for k in results[0]}
    if traces:
        payload["trace"] = torch.cat(traces)
    if not all(v.isfinite().all() and len(v) == n for v in payload.values()):
        raise ValueError("Partial or nonfinite batch")
    if name == "input" and n == 200 and payload["pred"].tolist() != study.audit["inputs"][route]["predictions"]:
        raise ValueError("Input mismatch")
    gap = compare_native(study, route, payload) if name == "diffpure" and n == 200 else None
    audit = dict(dataset=ds, n=n, time_s=sum(seconds), first_batch_s=seconds[0], batch=bs,
                 peak_mib=torch.cuda.max_memory_allocated() / 2**20, native_max_delta=gap,
                 image_sha256=p.r.digest([payload["image"]]), pred_sha256=p.r.digest([payload["pred"]]))
    return payload, audit


def run(dataset, groups, device, smoke=False):
    cfg = p.settings()
    study = p.r.load(dataset, device)
    full_record = p.record(study)
    print(dataset, "original", [k["correct"] for k in study.audit["inputs"].values()], flush=True)
    if not smoke:
        p.base.bind(p.DOC / dataset / "cohort.json", full_record)
    pipe = p.Pipeline(dataset, device, smoke)
    for name in (name for group in groups for name in cfg["groups"][group]):
        torch.cuda.reset_peak_memory_stats(device)
        provenance = pipe.build(name)
        if not smoke and p.METHODS[name].mode in ("public", "paper"):
            meta = p.r.sar.read_json(p.pairs.folder(dataset) / "training.json")
            if not meta["stopped"] or meta["best_sha"] != provenance["perturbation"]["sha256"]:
                raise ValueError("Freeze the validation-selected training run before evaluation")
        for route in (p.ROUTES[1],) if smoke else p.ROUTES:
            path = path_for(dataset, name, route)
            stamp = binding(full_record, name, route, provenance)
            if not smoke and path.with_suffix(".json").exists():
                result = cache.cached(path, stamp)
                audit = p.r.sar.read_json(path.with_suffix(".json"))["audit"]
            else:
                result, audit = apply(study, pipe, name, route, 4 if smoke else len(study.ids), cfg["seed"])
                if not smoke:
                    digest = p.r.sar.save_tensor(path, result)
                    atomic_json(path.with_suffix(".json"), dict(identity=stamp, sha256=digest, audit=audit))
            n = len(result["pred"])
            correct = int((result["pred"] == study.labels[:n]).sum())
            print("smoke" if smoke else "fixed", dataset, name, route, f"{correct}/{n}",
                  "RMSE %.2f SSIM %.4f" % (result["rmse"].mean(), result["ssim"].mean()),
                  "%.1fs %.0fMiB" % (audit["time_s"], audit["peak_mib"]), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    parser.add_argument("groups", nargs="+", choices=list(p.settings()["groups"]))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(args.dataset, args.groups, p.r.rgb.only_device(), args.smoke)
