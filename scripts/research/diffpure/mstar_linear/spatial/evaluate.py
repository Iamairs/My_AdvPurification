"""Score a predeclared set of DDIM-20 ablations on one card, or recount completed runs on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.spatial import audit, evaluation as ev, protocol as proto, summary


def restore(path, order, name):
    meta = resources.read_json(path.with_suffix(".json"))
    if meta["name"] != name or meta["sha256"] != file_hash(path) or meta["order"] != order:
        raise ValueError("Changed evaluation identity or partial snapshot")
    record = torch.load(path, weights_only=True, map_location="cpu")
    if record["name"] != name or record["order"] != order or order["script"] != file_hash(ev.__file__):
        raise ValueError("Mismatched cached result")
    return record["values"]


def evaluate(plan, cfg, device, arithmetic, *, recount=False):
    folder = proto.root(cfg)/plan
    if recount:
        order = resources.read_json(folder/"input.json")["order"]
    else:
        bundle = ev.setup(cfg, device, arithmetic, plan)
        order = bundle["order"]
    if order["name"] != plan or order["methods"] != list(ev.PLANS[plan]):
        raise ValueError("Changed plan")
    groups = {}
    y = torch.arange(10).repeat(order["count"]//10)
    for name in order["methods"]:
        path = folder/(name+".pt")
        start = time.monotonic()
        if not recount and not path.with_suffix(".json").exists():
            values = ev.evaluate_group(cfg, bundle, name, device)
            record = dict(order=order, name=name, values=values)
            digest = resources.save_tensor(path, record)
            atomic_json(path.with_suffix(".json"), dict(sha256=digest, order=order, name=name))
        group = groups[name] = restore(path, order, name)
        for source in order["sources"]:
            r, _ = summary.summarize(group, groups["input"], name, source, y)
            print(plan, name, source, "correct", r["correct"], "strict", r["strict"],
                  "all_better", r["improved"], "RMSE", round(r["rmse"], 4),
                  "g", round(r["gain"], 4) if source != "clean" else "-", flush=True)
        print(name, "elapsed", round(time.monotonic()-start, 2), "s", flush=True)
    summary.write(plan, order, groups, y)
    summary.verify(plan)
    audit.run(cfg, plan)
    print("verified", plan, "peak MiB", round(torch.cuda.max_memory_allocated()/2**20) if not recount else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="+", choices=list(ev.PLANS))
    parser.add_argument("--recount", action="store_true")
    args = parser.parse_args()
    if not args.recount and torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one physical GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        for plan in args.plans:
            evaluate(plan, cfg, torch.device("cuda:0"), dict(**policy, attention="math"), recount=args.recount)
