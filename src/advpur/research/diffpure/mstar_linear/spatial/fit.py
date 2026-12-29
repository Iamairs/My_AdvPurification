"""A fixed 2x2 pilot on registered training pairs, with no image classifier in the loss."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import torch

from .....common.artifacts import atomic_json, file_hash
from .. import inference, resources, training
from ..resources import read_json, tensor_digest
from . import evidence as ev, gate, protocol as proto, reverse as rev

SEED = 37740
STEPS = 1200
PAIRS = 4
INTERVAL = 200
LOG = 40
LR = 1.e-3
EMA = .985


def local_record(cfg, identity):
    meta = read_json(proto.RESULTS/"local.json")
    path = proto.root(cfg)/"local.pt"
    if (not meta["passed"] or meta["model"] != file_hash(path) or meta["identity"] != identity
            or file_hash(proto.RESULTS/"local.csv") != meta["table"]
            or any(meta["code"][Path(p).name] != file_hash(p) for p in (proto.__file__, ev.__file__, gate.__file__))):
        raise ValueError("Wrong or incomplete local pilot")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if any(meta[k] != v for k, v in payload["spec"].items()):
        raise ValueError("The local coefficients do not belong to this pilot")
    return payload["calibration"], meta


def draws(n, steps=STEPS):
    if steps % 80 or n < PAIRS:
        raise ValueError("Expected complete four-pass DDIM schedules")
    generator = torch.Generator().manual_seed(SEED+10)
    draws = torch.cat([torch.randperm(80, generator=generator) for _ in range(steps//80)])
    return training.order(n, steps, PAIRS, SEED), draws % 20, draws >= 60


def settings(model, identity, local, arithmetic):
    return dict(scope="development_only", identity=identity, local_sha256=local["model"], arithmetic=arithmetic,
                order_seed=SEED, steps=STEPS, pairs=PAIRS, log=LOG, interval=INTERVAL, peak_lr=LR, ema=EMA,
                direction_weight=rev.DIRECTION_WEIGHT, edge_weight=rev.EDGE_WEIGHT, noise_weight=rev.NOISE_WEIGHT,
                grid=rev.Schedule(model.process, rev.LEVEL).grid, clean_slots=PAIRS,
                controls=list(rev.METHODS), code=proto.source_hashes(__file__, ev.__file__, rev.__file__,
                proto.__file__, training.__file__, rev.Schedule.__init__.__code__.co_filename))


@torch.no_grad()
def prepare(pur, train, calibration, identity, device):
    pairs = torch.stack((train.clean, train.observed), 1).to(device)
    maps = []
    fields = proto.fields(train.clean, "train", device)
    for s in gate.batches(train.clean):
        x = pairs[s].flatten(0, 1)
        matched = [z[s].to(device).repeat_interleave(2, dim=0) for z in fields]
        c = rev.context(pur, x, matched, identity["training_gain"], calibration)
        maps.append(c.unflatten(0, (-1, 2)))
    values = torch.cat(maps)
    if not values.isfinite().all() or values.shape != (len(train), 2, ev.CHANNELS, 128, 128):
        raise ValueError("Invalid spatial training observations")
    return pairs, values


def training_state(pur, update, board, x, maps, field, k, rollout):
    """Unroll the model to the sampled time without teacher forcing the noisy prefix."""
    with torch.no_grad():
        if rollout:
            state = rev.trajectory(pur, update, board, x, field, maps, stop=k)
        else:
            a, b = board.ab[board.grid[k]]
            state = a*(2*x-1)+b*field
        eps = rev.noise(pur, state, board.grid[k])
    return state, eps


def init(device):
    torch.manual_seed(SEED)
    update = rev.Update().to(device)
    ema = copy.deepcopy(update).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(update.parameters(), lr=LR, weight_decay=0., fused=device.type == "cuda")
    return update, ema, optimizer


def load_snapshot(path, spec, method, *, finished):
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    step = snapshot["step"]
    if (snapshot["settings"] != spec or snapshot["method"] != method or not 0 < step <= STEPS
            or step % INTERVAL or (finished and step != STEPS)
            or snapshot["digest"] != tensor_digest(snapshot["ema"].values())
            or [r["step"] for r in snapshot["trace"]] != list(range(LOG, step+1, LOG))
            or any(not p.isfinite().all() for p in snapshot["ema"].values())):
        raise ValueError("Unexpected snapshot, ablation, weights or progress")
    return snapshot


def load_update(root, spec, method, device):
    path = root/method/"last.pt"
    model = rev.Update()
    record = read_json(proto.RESULTS/"training.json")
    if record["groups"][method]["sha256"] != file_hash(path) or record["settings"] != spec:
        raise ValueError("Unverified update")
    snapshot = load_snapshot(path, spec, method, finished=True)
    model.load_state_dict(snapshot["ema"], strict=True)
    return model.eval().requires_grad_(False).to(device)


def train_one(pur, paired, context, spec, method, folder, device):
    use_local = rev.local_enabled(method)
    update, ema, optimizer = init(device)
    start, elapsed, trace = 0, 0., []
    board = rev.Schedule(pur.process, rev.LEVEL)
    indices, times, prefixes = draws(len(paired))
    target = folder/"last.pt"
    stamp = dict(initial=tensor_digest(update.parameters()), draws=tensor_digest([indices, times, prefixes]))
    if target.is_file():
        snap = load_snapshot(target, spec, method, finished=False)
        if snap["stamp"] != stamp:
            raise ValueError("Changed optimizer schedule or initialization")
        start, trace = snap["step"], snap["trace"]
        elapsed = trace[-1]["seconds"]
        update.load_state_dict(snap["update"])
        ema.load_state_dict(snap["ema"])
        optimizer.load_state_dict(snap["optimizer"])
    torch.cuda.reset_peak_memory_stats(device)
    print("training", method, start, "->", STEPS, "params", sum(p.numel() for p in update.parameters()), flush=True)
    stats = torch.zeros(7, device=device)
    parameters = list(update.parameters())
    shadow = list(ema.parameters())
    clock = time.monotonic()
    for step in range(start+1, STEPS+1):
        i = step-1
        ids = indices[i].to(device)
        clean, adversarial = paired[ids].unbind(1)
        observed = torch.cat((clean, adversarial))
        maps = torch.cat(context[ids].unbind(1)) if use_local else rev.empty_context(observed)
        gen = torch.Generator(device=device).manual_seed(SEED+5000+step)
        field = torch.randn(clean.shape, device=device, generator=gen).repeat(2, 1, 1, 1)
        k = int(times[i])
        state, eps = training_state(pur, update, board, observed, maps, field, k, bool(prefixes[i]))
        optimizer.param_groups[0]["lr"] = LR*(.1+.9*.5*(1+math.cos(math.pi*i/STEPS)))
        optimizer.zero_grad(set_to_none=True)
        pred, _ = rev.predict(update, board, k, observed, state, eps, maps)
        objective, detail = rev.loss(pred, clean, adversarial, state, board, k, method)
        objective.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, parameters, 1-EMA)
            stats += torch.cat((objective.detach()[None], detail, grad[None]))
        if step % LOG == 0:
            values = (stats/LOG).tolist()
            if not all(math.isfinite(v) for v in values) or min(values[0], values[-1]) <= 0:
                raise FloatingPointError(f"Invalid update at step {step}")
            stats.zero_()
            fields = ("loss", "pixels", "edges", "noise", "projection_squared", "projection", "gradient")
            item = dict(step=step, **dict(zip(fields, values, strict=True)),
                        seconds=round(elapsed+time.monotonic()-clock, 2),
                        peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            trace.append(item)
            atomic_json(folder/"trace.json", trace)
            if step == LOG or step % INTERVAL == 0:
                print(method, step, "mse", round(item["pixels"], 5), "g", round(item["projection"], 5),
                      item["seconds"], "s", item["peak_mib"], "MiB", flush=True)
        if step % INTERVAL == 0:
            snapshot = dict(settings=spec, method=method, stamp=stamp, update=update.state_dict(),
                            optimizer=optimizer.state_dict(), ema=ema.state_dict(), step=step, trace=trace,
                            digest=tensor_digest(ema.state_dict().values()))
            resources.save_tensor(target, snapshot)
    final = load_snapshot(target, spec, method, finished=True)
    if final["digest"] == stamp["initial"]:
        raise ValueError("Unchanged network")
    return dict(sha256=file_hash(target), final=final["digest"], stamp=stamp, steps=STEPS,
                parameters=sum(p.numel() for p in parameters), last=trace[-1]), trace


def run(cfg, device, arithmetic):
    splits, identity = proto.development(cfg)
    calibration, local = local_record(cfg, identity)
    shared, _ = inference.load_trained("shared", device)
    pur = shared.purifier
    spec = settings(pur, identity, local, arithmetic)
    if any(p.requires_grad for p in pur.parameters()):
        raise ValueError("The prior must remain frozen")
    root = proto.root(cfg)
    print("preparing the training conditions", flush=True)
    paired, context = prepare(pur, splits["train"], calibration, identity, device)
    groups, trace = {}, []
    for method in rev.METHODS:
        result, history = train_one(pur, paired, context, spec, method, root/method, device)
        groups[method] = result
        trace.extend([dict(method=method, **item) for item in history])
        if result["stamp"] != groups["paired"]["stamp"]:
            raise ValueError("Unmatched controls")
    report = read_json(inference.RECORDS/"training.json")
    if (tensor_digest(pur.model.state_dict().values()) != report["stages"]["shared"]["ema"]
            or len({r["final"] for r in groups.values()}) != len(groups)):
        raise ValueError("Changed prior or identical ablation weights")
    proto.save_csv(proto.RESULTS/"training.csv", trace)
    atomic_json(proto.RESULTS/"training.json", dict(groups=groups, settings=spec,
                spatial_training_fields=tensor_digest(context.split(50)),
                table=file_hash(proto.RESULTS/"training.csv")))
    print("verified all groups", flush=True)
