"""Fit only the perturbation prior. No test samples or purification labels enter selection."""
from __future__ import annotations

import argparse
import math
import time

import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash, json_hash
from . import network, pairs


def settings(dataset, smoke):
    cfg = pairs.plan()
    run = dict(cfg["train"], **cfg["datasets"][dataset])
    if smoke:
        run.update(batch=4, epochs=2, check_steps=3, validation_count=12)
    return run


def identity(dataset, smoke, manifest):
    return dict(dataset=dataset, smoke=smoke, settings=settings(dataset, smoke), pairs=json_hash(manifest),
                classifier=manifest["classifier"], source=pairs.rgb.code(network.__file__, __file__),
                architecture="AAOpt 64x[1,2,2,2] res2 attention_ds16 heads4")


def model(run, device):
    return network.perturbation_unet(run["channels"], run["size"]).to(device, memory_format=torch.channels_last)


@torch.no_grad()
def validate(net, table, bank, run):
    """Fixed balanced validation, with independent uniform and AAOpt-time draws."""
    net.eval()
    rng = torch.Generator(device=bank.device).manual_seed(run["validation_seed"])
    n = run["validation_count"]
    row = torch.randperm(bank.size(1), generator=rng, device=bank.device)[:n]
    choice = torch.arange(n, device=bank.device) % bank.size(0)
    if n % 6 or len(row) != n:
        raise ValueError("Need equal numbers per perturbation type")
    values = {}
    for key, lo, hi in (("uniform", 0, 1000), ("window", 150, 350)):
        t = torch.randint(lo, hi, (n,), generator=rng, device=bank.device)
        results = []
        for j in range(0, n, run["batch"]):
            s = slice(j, j+run["batch"])
            target = bank[choice[s], row[s]]
            z = torch.randn(target.shape, device=target.device, generator=rng)
            noisy = network.corrupt(target, t[s], z, table)
            out = net(noisy.contiguous(memory_format=torch.channels_last), t[s])
            a, b = table[t[s]].float().view(-1, 2, 1, 1, 1).unbind(1)
            pred = (noisy-b*out)/a
            errors = [(out-z).square(), (noisy/b-z).square(), (pred-target).square(), target.square()]
            results.append(torch.stack([x.mean((1, 2, 3)) for x in errors], dim=1))
        v = torch.cat(results).double()
        if not v.isfinite().all():
            raise FloatingPointError("Nonfinite validation")
        values[key] = dict(zip(("eps_mse", "zero_eps_mse", "residual_mse", "zero_residual_mse"), v.mean(0).tolist()))
        values[key]["eps_by_type"] = v[:, 0].view(-1, 6).mean(0).tolist()
    net.train()
    return values


def fit(dataset, device, smoke=False, until=None):
    run = settings(dataset, smoke)
    output = pairs.folder(dataset, smoke)
    path, best = output / "resume.pt", output / "best.pt"
    bank, manifest = pairs.load(dataset, "train", device, smoke)
    val, vmanifest = pairs.load(dataset, "val", device, smoke)
    if manifest != vmanifest:
        raise ValueError("Different residual versions")
    stamp = identity(dataset, smoke, manifest)
    torch.manual_seed(run["seed"])
    net = model(run, device)
    table = network.schedule(device)
    generator = torch.Generator(device=device).manual_seed(run["seed"])
    optimizer = torch.optim.Adam(net.parameters(), lr=run["lr"], fused=True)
    bs, n = run["batch"], bank.size(1)
    per_epoch = math.ceil(n/bs)
    end = per_epoch * run["epochs"]
    if until is not None:
        if until < 1:
            raise ValueError("Invalid stop")
        end = min(end, until)
    step, bad, history, threshold, best_loss = 0, 0, [], math.inf, math.inf
    elapsed, partial, seen = 0., torch.zeros((), device=device), 0
    order = torch.empty(0, device=device, dtype=torch.long)
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["identity"] != stamp or state["best_sha"] != file_hash(best):
            raise ValueError("Unbound resume")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        torch.cuda.set_rng_state(state["cuda"])
        step, bad, threshold = state["step"], state["bad"], state["threshold"]
        best_loss, history, elapsed = state["best_loss"], state["history"], state["elapsed"]
        order = state["order"].to(device)
        if state["stopped"] or step >= end:
            print("Already finished", dataset, step, flush=True)
            return
        del state
    tick = time.monotonic()
    print(dataset, "smoke" if smoke else "matched", "batch", bs, "parameters", sum(p.numel() for p in net.parameters()),
          "step", step, "max", end, "train/val", n, val.size(1), flush=True)
    while step < end:
        pos = step % per_epoch
        if pos == 0:
            order = torch.randperm(n, device=device, generator=generator)
        ix = order[pos*bs:(pos+1)*bs]
        choice = torch.randint(0, bank.size(0), (len(ix),), device=device, generator=generator)
        delta = bank[choice, ix]
        t = torch.randint(0, 1000, (len(ix),), device=device, generator=generator)
        z = torch.randn(delta.shape, device=device, generator=generator)
        noisy = network.corrupt(delta, t, z, table)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=run["mixed_precision"] == "bf16"):
            pred = net(noisy.contiguous(memory_format=torch.channels_last), t)
            loss = F.mse_loss(pred, z)
        loss.backward()
        optimizer.step()
        step += 1
        partial += loss.detach()*len(ix)
        seen += len(ix)
        if step in (1, 10, 50, 100, 250) or step % 500 == 0:
            print(dataset, "step", step, "train", round(float(partial)/seen, 7),
                  "s", round(time.monotonic()-tick+elapsed, 1),
                  "peak_GiB", round(torch.cuda.max_memory_reserved()/2**30, 2), flush=True)
        if step % run["check_steps"] and step != end:
            continue
        scores = validate(net, table, val, run)
        metric = scores["uniform"]["eps_mse"]
        if not torch.isfinite(partial):
            raise FloatingPointError("Nonfinite training")
        if metric < best_loss:
            best_loss = metric
            pairs.sar.save_tensor(best, dict(identity=stamp, step=step, scores=scores, model=net.state_dict()))
        if metric < threshold * (1-run["min_relative"]):
            threshold, bad = metric, 0
        else:
            bad += 1
        stopped = (step >= run["min_steps"] and bad >= run["patience"]) or step >= per_epoch*run["epochs"]
        seconds = elapsed + time.monotonic()-tick
        history.append(dict(step=step, epochs=step/per_epoch, seconds=seconds, train=float(partial)/seen,
                            val=scores, patience=bad, peak_gib=torch.cuda.max_memory_reserved()/2**30))
        meta = dict(identity=stamp, step=step, best_loss=best_loss, history=history, stopped=stopped,
                    elapsed=seconds, best_sha=file_hash(best), threshold=threshold, bad=bad)
        pairs.sar.save_tensor(path, dict(**meta, generator=generator.get_state(), cuda=torch.cuda.get_rng_state(),
                                         order=order, model=net.state_dict(), optimizer=optimizer.state_dict()))
        atomic_json(output / "training.json", meta)
        print(dataset, "val", step, "eps %.7f window %.7f zero %.7f" % (
              metric, scores["window"]["eps_mse"], scores["window"]["zero_eps_mse"]),
              "bad", bad, "elapsed", round(seconds), flush=True)
        partial.zero_()
        seen = 0
        if stopped:
            break


def load_best(dataset, device, smoke=False):
    folder = pairs.folder(dataset, smoke)
    manifest = pairs.sar.read_json(folder / "pairs/manifest.json")
    stamp = identity(dataset, smoke, manifest)
    meta = pairs.sar.read_json(folder / "training.json")
    if meta["identity"] != stamp or meta["best_sha"] != file_hash(folder / "best.pt"):
        raise ValueError("Training run not bound to current data and code")
    ckpt = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    if ckpt["identity"] != stamp or ckpt["scores"]["uniform"]["eps_mse"] != meta["best_loss"]:
        raise ValueError("Unexpected validation score or identity")
    net = network.perturbation_unet(stamp["settings"]["channels"], stamp["settings"]["size"])
    net.load_state_dict(ckpt["model"], strict=True)
    return net.to(device).eval().requires_grad_(False), dict(identity=stamp, sha256=meta["best_sha"],
                                                              step=ckpt["step"], scores=ckpt["scores"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("mstar", "cifar10"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--until", type=int)
    args = p.parse_args()
    fit(args.dataset, pairs.rgb.only_device(), args.smoke, args.until)
