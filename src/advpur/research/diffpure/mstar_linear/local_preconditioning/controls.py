"""Extra baselines to isolate the information in y from the benefit of iterative diffusion."""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .....common.artifacts import atomic_json, file_hash
from ...semantic_reverse.paired_path import Schedule
from .. import training
from . import fit, model, protocol as p

BASELINES = ("full_input", "regression")


class Control(nn.Module):
    def __init__(self, net, process, method, window):
        super().__init__()
        if method not in BASELINES:
            raise ValueError(method)
        model.add_channels(net, extra=1 if method == "full_input" else 2)
        self.unet, self.process, self.method = net, process, method
        self.record = dict(window=window)
        self.gain = 8/255

    def epsilon(self, state, t, image):
        if self.method == "full_input":
            return self.unet(torch.cat((state, image*2-1), 1), t)[:, :1]
        cond, = model.context(image, self.record, "condition")
        return self.unet(torch.cat((image*2-1, cond), 1), torch.zeros_like(t))[:, :1]

    def forward(self, y, noise, level):
        if self.method == "regression":
            t = torch.zeros(len(y), device=y.device, dtype=torch.long)
            return (y-self.gain*self.epsilon(None, t, y)).clamp(0, 1)
        board = Schedule(self.process, level)
        z = board.start(y, noise)
        for k, t in enumerate(board.grid):
            clock = torch.full((len(y),), t, device=y.device, dtype=torch.long)
            eps = (checkpoint(self.epsilon, z, clock, y, use_reentrant=False)
                   if torch.is_grad_enabled() and z.requires_grad else self.epsilon(z, clock, y))
            z, _ = board.advance(z, eps, k)
        return ((z+1)*.5).clamp(0, 1)


def spec(cfg, data, method):
    opts = cfg["local_preconditioning"]
    return dict(**p.identity(cfg, data), method=method, window=opts["window"],
                objective="epsilon_mse" if method == "full_input" else "observed_minus_clean_in_8_over_255_units",
                params=dict(cfg["linear_retraining"]["direct75"], level=opts["level"]),
                code=file_hash(__file__), helper=file_hash(fit.__file__), model=file_hash(model.__file__))


def load(cfg, data, method, device):
    folder = p.folder(cfg)/method
    entry = p.read_json(folder/"training.json")
    path = folder/"ema.pt"
    if (entry["spec"] != spec(cfg, data, method) or entry["sha256"] != file_hash(path)
            or entry["trace"][-1]["step"] != entry["spec"]["params"]["steps"]):
        raise ValueError("Changed baseline protocol or weights")
    net, process = p.audited(cfg, "shared", device)
    result = Control(net, process, method, entry["spec"]["window"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    result.load_state_dict(state, strict=True)
    if p.tensor_digest(result.state_dict().values()) != entry["ema"]:
        raise ValueError("Incomplete baseline EMA")
    return result.eval().requires_grad_(False)


def train(cfg, data, device, method):
    out = p.folder(cfg)/method
    if (out/"training.json").exists():
        load(cfg, data, method, device)
        return
    identity = spec(cfg, data, method)
    params = identity["params"]
    torch.manual_seed(params["seed"])
    torch.cuda.reset_peak_memory_stats()
    net, process = p.audited(cfg, "shared", device, trainable=True)
    draws = training.Draws(p.BASELINE, params, data["train"], process, device)
    stamp = dict(initial=p.tensor_digest(net.parameters()), **draws.stamp, first_inputs=p.tensor_digest(draws.inputs(1)))
    if stamp != p.read_json(p.REPORT)["stages"][p.BASELINE]["initial"]:
        raise ValueError("Unmatched shared weights or sample order")
    network = Control(net, process, method, identity["window"]).eval()
    shadow = copy.deepcopy(network).eval().requires_grad_(False)
    weights, ema = list(network.parameters()), list(shadow.parameters())
    optimizer = torch.optim.AdamW(weights, lr=params["lr"], weight_decay=0., fused=True)
    trace = []
    sums = torch.zeros(4, device=device)
    start = time.monotonic()
    for i in range(1, params["steps"]+1):
        (state, t, target), y, _ = fit.batch(draws, i)
        if method == "regression":
            target = (y-draws.clean[draws.ids[i-1]])/network.gain
        optimizer.zero_grad(set_to_none=True)
        error = (network.epsilon(state, t, y)-target).square().flatten(1).mean(1)
        loss = error.mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, weights, 1-params["ema"])
            cut = 3*len(y)//4
            sums += torch.stack((loss, error[:cut].mean(), error[cut:].mean(), grad))
        if i % params["log_every"] == 0:
            vals = (sums/params["log_every"]).tolist()
            if not all(math.isfinite(v) for v in vals):
                raise FloatingPointError(method)
            sums.zero_()
            trace.append(dict(step=i, loss=vals[0], disturbed=vals[1], unchanged=vals[2], grad=vals[3],
                              seconds=round(time.monotonic()-start, 2), peak_mib=torch.cuda.max_memory_reserved()//2**20))
            atomic_json(out/"trace.json", trace)
            if i % params["save_every"] == 0 or i == params["log_every"]:
                print(method, trace[-1], flush=True)
    digest = p.resources.save_tensor(out/"ema.pt", shadow.state_dict())
    atomic_json(out/"training.json", dict(spec=identity, stamp=stamp, trace=trace, sha256=digest,
                parameters=sum(w.numel() for w in weights), ema=p.tensor_digest(shadow.state_dict().values())))
    load(cfg, data, method, device)
    print(method, "verified", digest, flush=True)
