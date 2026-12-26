"""Interleaved end-to-end single-prior timing and directional derivative checks on development data."""
import argparse
import gc
import random
import statistics
import time

import torch

import study as s
import foundation
import generate_joint
import publish_fidelity
import local_observations
from advpur.research.diffpure.shared_restore import cues

DEST = s.DOC/"cost"


def selected(spec, plan, device):
    entry = next(r for r in plan["models"] if "integrated" in r["methods"])
    mod, identity = publish_fidelity.load(spec, entry, device)
    return entry, mod, identity


def derivative(model, x, field, seed):
    """Fixed-field directional derivative of a label-free linear functional of the image."""
    rng = torch.Generator(device=x.device).manual_seed(seed)
    v = torch.randn(x.shape, generator=rng, device=x.device)
    v = v/v.norm()
    read = torch.randn(x.shape, generator=rng, device=x.device)
    point = x.detach().clamp(.05, .95).requires_grad_()
    out = model(point, field)
    outer = torch.autograd.grad((out*read).sum(), point)[0]
    if not torch.isfinite(outer).all() or outer.norm() <= 0:
        raise ValueError("Invalid input derivative")
    exact = float((outer*v).sum())
    identity = float((read*v).sum())
    table = []
    with torch.no_grad():
        for h in (.04, .02, .01, .005, .0025):
            p, q = (model(point+sign*h*v, field) for sign in (1, -1))
            delta = float(((p-q)*read).sum()/(2*h))
            table.append(dict(seed=seed, step=h, analytic=exact, fd=delta, identity=identity,
                              discrepancy=abs(delta-exact), norm=float(outer.norm())))
    return table


def count(call, checks, x, eps):
    hooks, hits = [], {}
    for key, module in checks.items():
        hits[key] = 0

        def mark(mod, inputs, output, label=key):
            hits[label] += 1
        hooks.append(module.register_forward_hook(mark))
    try:
        call(x, eps)
    finally:
        for hook in hooks:
            hook.remove()
    return hits


@torch.no_grad()
def measure(tag, calls, checks, x, noise, device, repeats):
    times, summary = [], []
    rng = random.Random(261229)
    for n in (1, 10):
        batch, eps = x[:n].contiguous(), noise[:n].contiguous()
        counts = {}
        for key, call in calls.items():
            counts[key] = count(call, checks, batch, eps)
            for _ in range(2):
                call(batch, eps)
        for rep in range(repeats):
            order = list(calls)
            rng.shuffle(order)
            for j, k in enumerate(order):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                live = torch.cuda.memory_allocated(device)
                start = time.perf_counter()
                result = calls[k](batch, eps)
                torch.cuda.synchronize(device)
                elapsed = 1e3*(time.perf_counter()-start)
                peak = torch.cuda.max_memory_allocated(device)
                if not torch.isfinite(result).all() or len(result) != n:
                    raise ValueError("Invalid inference")
                times.append(dict(group=tag, method=k, batch=n, repeat=rep, order=j, milliseconds=elapsed,
                                  per_image=elapsed/n, temporary_mib=(peak-live)/2**20, total_mib=peak/2**20))
                del result
        for k in calls:
            group = [r for r in times if r["method"] == k and r["batch"] == n]
            latency = [r["per_image"] for r in group]
            summary.append(dict(group=tag, method=k, batch=n, trials=len(group), median=statistics.median(latency),
                                low=min(latency), high=max(latency), temp_peak=max(r["temporary_mib"] for r in group),
                                total_peak=max(r["total_mib"] for r in group), **counts[k]))
            print(tag, k, n, round(summary[-1]["median"], 3), counts[k], flush=True)
    return times, summary


def integrated(spec, plan, x, field, device, repeats):
    entry, net, identity = selected(spec, plan, device)
    configurations = entry["methods"]
    measurements = ["integrated", plan["low"], plan["early"], "swap_single"]
    calls = {name: generate_joint.deployed(net, configurations[name]) for name in measurements}
    hooks = dict(enc=net.backbone.input_blocks[0], dec=net.backbone.output_blocks[-1], prediction=net.semantic)
    rows, chart = measure("integrated", calls, hooks, x, field, device, repeats)
    checks = []
    for name in dict.fromkeys(("integrated", plan["low"], plan["early"])):
        for i in range(3):
            values = derivative(calls[name], x[i:i+1], field[i:i+1], 6529+i)
            checks.extend(dict(method=name, **record) for record in values)
    return rows, chart, checks


def external(spec, x, field, device, repeats):
    family = foundation.Paths(spec, device)
    shared = family.model
    def direct(batch, noise):
        v = cues.early(shared, batch, noise)[1]
        return shared.classifier.backbone.fc(v)
    calls = {"descriptor": direct}
    calls.update({k: family.deployed(k) for k in ("pair", "short", "agree", "balanced")})
    hooks = dict(enc=shared.purifier.model.input_blocks[0], dec=shared.purifier.model.output_blocks[-1],
                 prediction=shared.classifier.backbone.layer4)
    return measure("shared", calls, hooks, x, field, device, repeats)


def main(args):
    device = args.device
    spec = s.setup(device)
    plan = s.read(s.paths.ROOT/args.plan)
    data, src = local_observations.paired(spec, "val")
    x = data["raw_current"][:s.BS].to(device)
    noise = local_observations.noise(data, "val", device)[:s.BS].to(device)
    info = dict(plan=s.json_hash(plan), observed=src, query_ids=data["ids"][:s.BS],
                generator="validation", samples_per_repeat=[1, s.BS], n_repeats=args.repeats,
                gpu=torch.cuda.get_device_name(device), pytorch=str(torch.__version__),
                code=s.signatures(__file__, publish_fidelity.__file__, generate_joint.__file__, foundation.__file__))
    dest = DEST/plan["tag"]
    s.paths.write_once(dest/"protocol.json", info)
    rows, summary, checks = integrated(spec, plan, x, noise, device, args.repeats)
    gc.collect()
    torch.cuda.empty_cache()
    outside, description = external(spec, x, noise, device, args.repeats)
    s.write_rows(dest/"cost.csv", summary+description)
    s.write_rows(dest/"runs.csv", rows+outside)
    s.write_rows(dest/"derivatives.csv", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    p.add_argument("--repeats", type=int, default=12)
    main(p.parse_args())
