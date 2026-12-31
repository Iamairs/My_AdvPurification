"""Run paired fixed-input MSTAR controls on a single visible GPU, one method at a time."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base, evaluate as ev
from advpur.research.divide_conquer import protocol as p, sampler as dc


def measure_mask(mask, truth, observed, clean):
    flat, other = mask.flatten(1).bool(), truth.flatten(1).bool()
    err = (observed-clean).square().flatten(1)
    return {"area": flat.float().mean(1), "mask_iou": (flat & other).sum(1)/(flat | other).sum(1).clamp_min(1),
            "perturbation_share": (err*flat).sum(1)/err.sum(1).clamp_min(1e-20)}


@torch.no_grad()
def run():
    opts = p.settings("mstar_linear")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "test"), required=True)
    parser.add_argument("--plans", nargs="+", choices=opts["plans"], default=["raw", "dc200", "u100", "u200"])
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    dev = p.device()
    cfg = base.configuration()
    data = base.development(cfg)
    chips, groups, aliases = ev.inputs(cfg, data, args.split)
    seeds = [opts["pilot_seed"]]
    if args.split == "test":
        groups = {k: groups[k] for k in opts["groups"]}
        aliases = {k: v for k, v in aliases.items() if k in groups}
        seeds = opts["test_seeds"]
    if args.seeds and not set(args.seeds).issubset(seeds):
        parser.error("Use a registered seed for this split")
    nets = ev.networks(cfg, data, dev)
    reader = nets[opts["reader"]]
    model, process = base.audited(cfg, opts["prior"], dev)
    np.testing.assert_allclose(process.alphas_cumprod, np.cumprod(1.-np.linspace(.0001, .02, 1000)), atol=1e-12, rtol=0)
    batch = opts["batch"]
    out = resolve_path(opts["output"])/args.split
    t0 = time.monotonic()
    print("MSTAR linear", args.split, opts["prior"], len(chips), list(groups), flush=True)
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        record = dict(split=args.split, ids=chips.ids, labels=chips.labels.tolist(), batch=batch,
                      inputs={k: p.digest([v]) for k,v in groups.items()}, archives=aliases,
                      resources=base.identity(cfg, data), prior=opts["prior"], mask_reader=opts["reader"],
                      readers=base.read_json(ev.cross.TABLES/"protocol.json")["readers"], arithmetic=arithmetic,
                      code=p.code_hashes(__file__, p.__file__, dc.__file__, ev.__file__, base.__file__))
        if (out/"protocol.json").exists() and base.read_json(out/"protocol.json") != record:
            raise ValueError("Evaluation resources changed, do not combine different results")
        atomic_json(out/"protocol.json", record)
        parts = [slice(i, i+batch) for i in range(0, len(chips), batch)]
        heat = {key: torch.cat([dc.attention(reader, x[s].to(dev)).cpu() for s in parts])
                for key, x in groups.items()}
        for seed in args.seeds or seeds:
            for method in args.plans:
                plan = dc.Plan(**opts["plans"][method]) if method != "raw" else None
                directory = out/f"{method}_{seed}"
                directory.mkdir(exist_ok=True)
                rows = []
                for key, val in groups.items():
                    target = directory/(key.replace("/", "__")+".pt")
                    identity = dict(protocol=json_hash(record), method=method, seed=seed, group=key,
                                    plan=asdict(plan) if plan else None)
                    if target.with_suffix(".json").exists():
                        payload = ev.cross.cached(target, identity)
                    else:
                        m = None
                        if plan and plan.mode != "uniform":
                            m = dc.select(heat[key], plan)
                        images, scores = [], []
                        for j, s in enumerate(parts):
                            x = val[s].to(dev)
                            # Paired batches. Every condition draws the same entry field.
                            # Shift, empty and attention also share the entire random stream.
                            torch.cuda.manual_seed(seed+j)
                            mask = m[s].to(dev) if m is not None else None
                            y = dc.sample(model, x, plan, mask) if plan else x
                            stats = ev.stats(y, chips.clean[s].to(dev), x, nets)
                            images.append(y.cpu())
                            scores.append({k: v.cpu() for k, v in stats.items()})
                        values = {k: torch.cat([s[k] for s in scores]) for k in scores[0]}
                        if m is not None:
                            values.update(measure_mask(m, dc.select(heat["clean"], plan), val, chips.clean))
                        payload = dict(output=torch.cat(images), mask=m, scores=values)
                        ev.cross.stamped_save(target, payload, identity)
                    result = ev.summarize(payload["scores"], chips.labels, opts["reader"])
                    if method == "raw" and key in aliases and result["origin"] != aliases[key]["cache_correct"]:
                        raise ValueError("Reading the archived inputs did not reproduce the original scores")
                    rows.append(dict(method=method, seed=seed, group=key, **result))
                    print(method, seed, key, result["origin"], "/", len(chips), "SSIM", round(result["ssim"], 4),
                          "area", round(result.get("area", 0), 4), "elapsed", round(time.monotonic()-t0, 1),
                          "s peak GB", round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
                base.save_csv(directory/"summary.csv", rows)


if __name__ == "__main__":
    run()
