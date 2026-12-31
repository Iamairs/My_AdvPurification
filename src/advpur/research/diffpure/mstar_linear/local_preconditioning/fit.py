"""Adapt the same shared EMA with identical data draws, loss and step budget."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from ...trajectory_bridge import path
from .. import training
from . import model, moments, protocol as p


def spec(cfg, data, method, stats):
    if method not in model.CONDITIONAL:
        raise ValueError("Existing direct75 EMA is already available")
    options = cfg["local_preconditioning"]
    params = dict(cfg["linear_retraining"]["direct75"], level=options["level"])
    return dict(**p.identity(cfg, data), method=method, params=params, statistics=json_hash(stats),
                objective="total_epsilon_mse", input_channels=3, train_cudnn_tf32=True,
                code={Path(f).name: file_hash(f) for f in (model.__file__, moments.__file__, __file__,
                                                          training.__file__, path.__file__)})


def load(cfg, data, method, device, *, record=None):
    if method == "direct":
        net, process = p.audited(cfg, p.BASELINE, device)
        return model.Denoiser(net, process, {"window": 8}, "direct").eval().requires_grad_(False)
    folder = p.folder(cfg)/method
    entry = p.read_json(folder/"training.json")
    stats = entry["record"]
    if (record is not None and stats != record) or entry["spec"] != spec(cfg, data, method, stats):
        raise ValueError("Changed training configuration, pairs or code")
    checkpoint = folder/"ema.pt"
    if entry["sha256"] != file_hash(checkpoint) or entry["trace"][-1]["step"] != entry["spec"]["params"]["steps"]:
        raise ValueError("EMA file or budget mismatch")
    net, process = p.audited(cfg, "shared", device)
    fitted = model.Denoiser(net, process, stats, method)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["spec"] != entry["spec"] or p.tensor_digest(state["ema"].values()) != entry["ema"]:
        raise ValueError("Corrupted EMA")
    fitted.load_state_dict(state["ema"], strict=True)
    return fitted.eval().requires_grad_(False)


def batch(draws, step):
    pos = draws.ids[step-1]
    y = path.observations(draws.clean[pos], draws.observed[pos], "direct75")
    k = int(draws.times[step-1])
    return draws.inputs(step), y, draws.board.ab[draws.board.grid[k]]


def train(cfg, data, device, method, *, until=None):
    if not torch.backends.cudnn.allow_tf32 or not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Use the original training arithmetic")
    opts = cfg["local_preconditioning"]
    record = moments.fit(data["train"], opts["window"], opts["bins"])
    identity = spec(cfg, data, method, record)
    params = identity["params"]
    steps, seed = params["steps"], params["seed"]
    limit = until or steps
    if not 1 <= limit <= steps or limit % params["log_every"]:
        raise ValueError("Stop only at a log boundary")
    out = p.folder(cfg)/method
    meta = out/"training.json"
    final, partial = out/"ema.pt", out/"resume.pt"
    if meta.is_file():
        load(cfg, data, method, device, record=record)
        print(method, "verified", steps, flush=True)
        return
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    unet, process = p.audited(cfg, "shared", device, trainable=True)
    initial = p.tensor_digest(unet.parameters())
    draws = training.Draws(p.BASELINE, params, data["train"], process, device)
    stamp = dict(initial=initial, **draws.stamp, first_inputs=p.tensor_digest(draws.inputs(1)))
    if stamp != p.read_json(p.REPORT)["stages"][p.BASELINE]["initial"]:
        raise ValueError("Data draws, initial weights or noise differ from original direct75")
    network = model.Denoiser(unet, process, record, method).eval()
    weights = list(network.parameters())
    shadow = copy.deepcopy(network).eval().requires_grad_(False)
    ema, current = list(shadow.parameters()), [x.detach() for x in weights]
    optimizer = torch.optim.AdamW(weights, lr=params["lr"], weight_decay=0., fused=True)
    start, elapsed, trace = 0, 0., []
    if partial.is_file():
        stored = torch.load(partial, map_location="cpu", weights_only=True)
        if stored["spec"] != identity or stored["stamp"] != stamp:
            raise ValueError("Only resume the identical training run")
        network.load_state_dict(stored["current"])
        shadow.load_state_dict(stored["ema"])
        optimizer.load_state_dict(stored["optimizer"])
        trace = stored["trace"]
        start, elapsed = trace[-1]["step"], trace[-1]["seconds"]
        del stored
    if limit < start:
        raise ValueError("Requested step already passed")
    print("train", method, start, "->", limit, "fixed batch and first input verified", flush=True)
    begin = time.monotonic()
    sums = torch.zeros(5, device=device)
    for i in range(start+1, limit+1):
        (state, t, truth), y, ab = batch(draws, i)
        optimizer.zero_grad(set_to_none=True)
        cond = model.context(y, record, method)
        eps = network.epsilon(state, t, ab, cond)
        errors = (eps-truth).square().flatten(1).mean(1)
        loss = errors.mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, current, 1-params["ema"])
            cut = 3*len(y)//4
            sums += torch.stack((loss, errors[:cut].mean(), errors[cut:].mean(), t[0].float(), grad))
        if i % params["log_every"]:
            continue
        values = (sums/params["log_every"]).tolist()
        if not all(math.isfinite(v) for v in values) or min(values[0], values[-1]) <= 0:
            raise FloatingPointError(method)
        sums.zero_()
        row = dict(step=i, loss=values[0], disturbed=values[1], unchanged=values[2],
                   time_index=values[3], grad=values[4], seconds=round(elapsed+time.monotonic()-begin, 2),
                   peak_mib=torch.cuda.max_memory_reserved(device)//2**20)
        trace.append(row)
        atomic_json(out/"trace.json", trace)
        print(method, row, flush=True)
        if i % params["save_every"] == 0 or i == limit:
            p.resources.save_tensor(partial, dict(spec=identity, stamp=stamp, trace=trace, current=network.state_dict(),
                                                 ema=shadow.state_dict(), optimizer=optimizer.state_dict()))
    if limit < steps:
        return
    digest = p.tensor_digest(shadow.state_dict().values())
    sha = p.resources.save_tensor(final, dict(spec=identity, ema=shadow.state_dict()))
    result = dict(spec=identity, stamp=stamp, record=record, ema=digest, sha256=sha, trace=trace,
                  parameters=sum(w.numel() for w in weights))
    atomic_json(meta, result)
    load(cfg, data, method, device, record=record)
    partial.unlink()
    print("verified", method, sha, flush=True)
