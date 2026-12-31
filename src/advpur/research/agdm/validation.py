"""Validation-only checks, scale selection, and a deliberately separate stress condition."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

import torch

from ...common.artifacts import atomic_json
from ...common.evaluation.arithmetic import arithmetic_identity
from .guidance import Policy
from .reference import read
from .reliability import calibrate
from .resources import auxiliary, development, folder, res
from .sampling import DDPM, prior


def verify(sampler, x, reader, temp):
    """Real U-Net and auxiliary net. Compare two steps with a literal native autograd graph."""
    with torch.no_grad():
        original = reader(x)
        torch.testing.assert_close(read(reader, x)[0], original)
        t = torch.tensor([1, 69], device=x.device)
        state = sampler.process.q_sample(2*x-1, t)
        upstream = sampler.process.p_mean_variance(sampler.unet, state, t)
        errors = {}
        for key, z in zip(("mean", "log_variance", "pred_xstart"), sampler.posterior(state, t)):
            errors[key] = (upstream[key]-z).abs().max().item()
            torch.testing.assert_close(z, upstream[key], rtol=1e-5, atol=2e-6)
    short = deepcopy(sampler.settings)
    short["sampling"].update(levels=2, t_gate=1)
    check = DDPM(sampler.unet, sampler.process, sampler.guide, short)
    x = x.clone().requires_grad_(True)
    p = Policy(scale=20., category="reference", multi=True, late=True, gate="joint", sar="both")
    a = check.run(x, p, 54922, temperature=temp)
    u, = torch.autograd.grad(reader(a).square().sum(), x)
    b = check.run(x, p, 54922, temperature=temp, replay=False)
    v, = torch.autograd.grad(reader(b).square().sum(), x)
    with torch.no_grad():
        c = check.run(x, p, 54922, temperature=temp)
    errors.update(output=(a.detach()-b.detach()).abs().max().item(),
                  inference=(b.detach()-c).abs().max().item(),
                  gradient_rel_l2=((u-v).norm()/v.norm()).item(),
                  gradient_cosine=float(torch.cosine_similarity(u.flatten(1), v.flatten(1)).min()))
    if (not torch.isfinite(u).all() or not v.norm() > 0 or errors["gradient_rel_l2"] > 1e-4
            or max(errors["output"], errors["inference"]) > 2e-5):
        raise ValueError(f"Replay validation failed: {errors}")
    return errors


@torch.no_grad()
def evaluate(sampler, reader, x, clean, y, policy, temp, baseline, batch=10):
    start = perf_counter()
    seed = sampler.settings["calibration"]["seed"]
    images = torch.cat([sampler.run(z, policy, seed+2000+j, obs_seed=seed+1000+j, temperature=temp)
                        for j, z in enumerate(x.split(batch))])
    if not images.isfinite().all():
        raise FloatingPointError("Invalid purification")
    logits = reader(images)
    correct = logits.argmax(1) == y
    rec = dict(n=len(y), correct=int(correct.sum()),
               rmse255=float((images-clean).square().flatten(1).mean(1).sqrt().mean()*255))
    if baseline is not None:
        base, base_correct = baseline
        rec.update(rescued=int((~base_correct & correct).sum()), hurt=int((base_correct & ~correct).sum()),
                   change255=float((images-base).square().flatten(1).mean(1).sqrt().mean()*255))
    rec["seconds"] = perf_counter()-start
    return rec, (images, correct)


def select_scale(records):
    def rank(k):
        a, b = records[k]["clean"], records[k]["pgd"]
        return (a["correct"]+b["correct"], -a["rmse255"]-b["rmse255"])
    return max(records, key=rank)


def validate(cfg, device):
    settings = cfg["agdm"]
    data = development(cfg)
    aux, best = auxiliary(cfg, data, device)
    reader, _ = res.frozen_reader(cfg, data, device)
    calibration, groups, y = calibrate(settings, aux, data["val"], device)
    print("Validation-only reference diagnostics", calibration["temperature"], flush=True)
    for key, info in calibration["stats"].items():
        print(key, info["correct"], info["rank_auc"], info["quartile_errors"], flush=True)
    unet, process, meta = prior(cfg, device)
    sampler = DDPM(unet, process, aux, settings)
    temp = calibration["temperature"]
    check = verify(sampler, groups["pgd"][:2], reader, temp)
    print("Real models, posterior and gradient check", check, flush=True)
    dest = folder(cfg)/"validation.json"
    identity = dict(auxiliary=best, native=meta, arithmetic=arithmetic_identity(),
                    settings={k: settings[k] for k in ("calibration", "observation", "sampling")})
    report = dict(identity=identity, calibration=calibration, verification=check, trials={})
    if dest.is_file():
        prev = res.read_json(dest)
        if prev["identity"] != identity or prev["calibration"]["ids"] != calibration["ids"]:
            raise ValueError("Validation protocol mismatch")
        report["trials"] = prev["trials"]
    baseline = {}

    def assess(name, policy):
        if name in report["trials"] and policy.scale:
            return report["trials"][name]
        row = dict(policy=asdict(policy))
        for key, x in groups.items():
            record, out = evaluate(sampler, reader, x, groups["clean"], y, policy, temp, baseline.get(key))
            if not policy.scale:
                baseline[key] = out
            row[key] = record
            print(name, key, record, flush=True)
        report["trials"][name] = row
        atomic_json(dest, report)
        return row

    assess("ddpm", Policy(scale=0))
    grid = settings["calibration"]["scales"]
    scales = {s: assess(f"fixed_{s}", Policy(scale=s)) for s in grid}
    best_scale = select_scale(scales)
    late = {s: assess(f"late_{s}", Policy(scale=s, late=True, multi=True)) for s in grid}
    peak = select_scale(late)
    controls = {mode: assess(mode, Policy(scale=peak, multi=True, late=True, gate=mode))
                for mode in ("entropy", "variance", "joint")}
    # Keep the three candidate rules separate from the unconditional baseline.
    chosen = select_scale(controls)
    report["selection"] = dict(constant=best_scale, late=peak, control=chosen)
    report["peak_allocated_mb"] = torch.cuda.max_memory_allocated()/2**20
    atomic_json(dest, report)
    print("Validation locked", report["selection"], flush=True)
