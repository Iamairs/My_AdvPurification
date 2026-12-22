"""Fit clean-only controls with identical minibatches and evaluate paired DDIM endpoints."""
import argparse
import time

import torch
import torch.nn.functional as F

from collect_transport_full import (
    DEFAULT, LEVELS, atomic_json, file_hash, json_hash, read, resolve_path, save,
)
from train_clean_transport import TransportNet
from train_clean_curve_predictor import CurveNet, features

RUNS = [("full", 6301), ("input", 6301), ("single", 6301), ("predict", 6101),
        ("full", 6302), ("full", 6303)]


def load_batch(path, keys):
    if read(path.with_suffix(".json")) != dict(ids=keys, sha256=file_hash(path)):
        raise ValueError(f"Batch identity or hash mismatch at {path}")
    batch = torch.load(path, weights_only=True, map_location="cpu")
    if batch["ids"] != keys:
        raise ValueError(f"Source order changed at {path}")
    return batch


def batches(out, spec, stage):
    _, split, count, *_ = next(plan for plan in spec["plans"] if plan[0] == stage)
    ids = spec["ids"][split][:count]
    for j in range(0, count, spec["batch"]):
        yield load_batch(out / stage / f"{j:04d}.pt", ids[j:j + spec["batch"]])


def clean_data(out, spec, stage):
    views = [b["views"]["clean"] for b in batches(out, spec, stage)]
    return tuple(torch.cat([v[key] for v in views]) for key in ("x", "q", "z"))


def inputs(kind, f, q):
    if kind in ("input", "predict"):
        return f
    return torch.cat([f, q[:, -1:] if kind == "single" else q], 1)


def model_for(kind, channels):
    return CurveNet(len(LEVELS)) if kind == "predict" else TransportNet(channels)


def moments(x):
    return x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True).clamp_min(1e-5)


def train(args, out, spec):
    x, q, z = clean_data(out, spec, "train")
    f = features(x)
    root = out / "models"
    root.mkdir(exist_ok=True)
    for kind, seed in RUNS:
        path = root / f"{kind}_{seed}.pt"
        steps = 2500 if kind == "predict" else 3000
        meta = dict(kind=kind, seed=seed, steps=steps, n=len(x), protocol=json_hash(spec),
                    batch=24, lr=.002, eta_min=.0002, optimizer="AdamW", fit="clean only")
        if path.exists():
            if torch.load(path, weights_only=True, map_location="cpu")["meta"] != meta:
                raise ValueError(f"Stale training protocol at {path}")
            continue
        raw = inputs(kind, f, q)
        target = F.avg_pool2d(z - x, 4)
        offset, scale = torch.zeros(1), torch.ones(1)
        if kind == "predict":
            target = q
            offset, scale = moments(q)
        else:
            raw = raw.to(args.device)
        mean, std = moments(raw)
        train_x = ((raw - mean) / std).to(args.device)
        train_y = ((target - offset) / scale).to(args.device)
        torch.manual_seed(seed)
        net = model_for(kind, raw.shape[1]).to(args.device)
        opt = torch.optim.AdamW(net.parameters(), lr=meta["lr"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=meta["eta_min"])
        rng = torch.Generator().manual_seed(seed)
        losses = []
        start = time.monotonic()
        for i in range(steps):
            indices = torch.randint(len(x), (24,), generator=rng)
            loss = F.mse_loss(net(train_x[indices]), train_y[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if (i + 1) % 500 == 0 or i == 0:
                if not torch.isfinite(loss):
                    raise ValueError(f"Training failed for {kind} at step {i+1}")
                losses.append([i+1, loss.item()])
                print(kind, seed, i+1, loss.item(), round(time.monotonic()-start, 1), flush=True)
        if not all(torch.isfinite(v).all() for v in net.parameters()):
            raise ValueError("Non-finite weights")
        save(path, dict(meta=meta, state=net.cpu().state_dict(), mean=mean.cpu(), std=std.cpu(),
                        offset=offset, scale=scale, losses=losses))
    atomic_json(root / "training.json", {p.name: file_hash(p) for p in sorted(root.glob("*.pt"))})


def load_models(out, spec, device):
    hashes = read(out / "models/training.json")
    models = {}
    for kind, seed in RUNS:
        path = out / "models" / f"{kind}_{seed}.pt"
        if file_hash(path) != hashes[path.name]:
            raise ValueError("Model hash mismatch")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["meta"]["protocol"] != json_hash(spec):
            raise ValueError("Training and cache protocol differ")
        net = model_for(kind, ck["mean"].shape[1])
        net.load_state_dict(ck["state"])
        net.to(device).eval().requires_grad_(False)
        params = tuple(ck[k].to(device) for k in ("mean", "std", "offset", "scale"))
        models[kind, seed] = (net, *params)
    return models


def estimate(models, kind, f, q, seed=6301):
    net, mean, std, offset, scale = models[kind, seed]
    return net((inputs(kind, f, q) - mean) / std) * scale + offset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(.04, args.device)
    out = resolve_path(args.output)
    train(args, out, read(out / "protocol.json"))
