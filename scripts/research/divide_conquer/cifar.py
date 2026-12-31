"""Run CIFAR-10 PGD+EOT and 20-vote evaluation with two serialized ranks on one GPU."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear.cross_attack.protocol import stamped_save, cached
from advpur.research.divide_conquer import cifar as bench, protocol as p, sampler as dc


def data_stamp(cfg, variant, seed, graph, smoke, arithmetic, x, y, ids, order):
    long, short = bench.plans(cfg, variant)
    return dict(profile="smoke" if smoke else "cifar10_author_script_mirrors",
                variant=variant, config=cfg, seed=seed, graph=graph, input_sha256=p.digest([x, y, ids]),
                dataset_ids=ids.tolist(), labels=y.tolist(), batches=[b.tolist() for b in order],
                defense=asdict(long), proxy=asdict(short), arithmetic=arithmetic, torch=str(torch.__version__),
                code=p.code_hashes(p.__file__, dc.__file__, bench.__file__) | {"entry": p.code_hashes(__file__)["cifar.py"]})


def evaluate(args, device, arithmetic):
    cfg = p.settings("cifar10")
    seed = cfg["seed"] if args.seed is None else args.seed
    x, y, ids = p.cifar_data(cfg)
    x, y = x[ids], y[ids]
    batches = bench.batches(len(x), cfg["batch"])
    if args.smoke:
        cfg["pgd"].update(iterations=3, eot=4)
        cfg["votes"] = 1
        batches = batches[:1]
    if not 1 <= args.until <= 16:
        raise ValueError("Specify 1..16 batches")
    variant = args.variant
    path = resolve_path(cfg["output"])/("smoke" if args.smoke else "eval")/f"{variant}_{seed}"
    if args.eager:
        path = path.with_name(path.name+"_eager")
    meta = data_stamp(cfg, variant, seed, not args.eager, args.smoke, arithmetic, x, y, ids, batches)
    if args.smoke:
        path = path/json_hash(meta)[:10]
    if (path/"protocol.json").exists() and json.loads((path/"protocol.json").read_text(encoding="utf8")) != meta:
        raise ValueError("Changed CIFAR protocol. Choose a separate versioned output.")
    atomic_json(path/"protocol.json", meta)
    reader, model = p.cifar_models(cfg, device)
    long, short = bench.plans(cfg, variant)
    proxy = dc.Defense(reader, model, short, author_rgb=True).eval()
    final = dc.Defense(reader, model, long, author_rgb=True).eval()
    evaluate_grad = bench.proxy_grad if args.eager else None
    print("CIFAR-10", meta["profile"], variant, seed, "PGD", cfg["pgd"], "votes", cfg["votes"], flush=True)
    t0 = time.monotonic()
    states = [None, None]
    totals = {"clean": 0, "adv": 0, "n": 0}
    for i, idx in enumerate(batches[:args.until]):
        rank = i % 2
        xx, yy = x[idx].to(device), y[idx].to(device)
        identity = dict(protocol=json_hash(meta), batch=i, ids=ids[idx].tolist())
        folder = path/f"b{i:02d}"
        folder.mkdir(exist_ok=True)
        ready = folder/"pgd.pt"
        if ready.with_suffix(".json").exists():
            pgd = cached(ready, identity)
        else:
            if evaluate_grad is None:
                evaluate_grad = bench.ReplayGradient(proxy, xx, yy)
                print("gradient replay verified", evaluate_grad.audit, flush=True)
                atomic_json(path/"replay.json", evaluate_grad.audit)
            if states[rank] is None:
                torch.cuda.manual_seed(seed)
            else:
                torch.cuda.set_rng_state(states[rank])
            start = time.monotonic()
            def status(j, result):
                if j == 1 or j % 20 == 0 or j == cfg["pgd"]["iterations"]:
                    torch.cuda.synchronize()
                    row = dict(batch=i, iteration=j, seconds=round(time.monotonic()-start, 3),
                               peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 3),
                               reserved_gb=round(torch.cuda.memory_reserved()/1.e9, 3))
                    print("PGD", row, flush=True)
                    atomic_json(path/"progress.json", row)
            adv = bench.pgd(proxy, xx, yy, cfg["pgd"], evaluate=evaluate_grad, report=status)
            with torch.no_grad():
                pgd = dict(observed=adv.cpu(), rng=torch.cuda.get_rng_state(), clean_pred=reader(xx).argmax(1).cpu(),
                           adv_pred=reader(adv).argmax(1).cpu(), seconds=time.monotonic()-start)
            stamped_save(ready, pgd, identity)
        torch.cuda.set_rng_state(pgd["rng"])
        for key, current in (("clean", xx), ("adv", pgd["observed"].to(device))):
            saved = folder/(key+".pt")
            if saved.with_suffix(".json").exists():
                value = cached(saved, identity)
                torch.cuda.set_rng_state(value["rng"])
            else:
                start = time.monotonic()
                value = bench.predict(final, current, xx, cfg["votes"])
                value.update(rng=torch.cuda.get_rng_state(), seconds=time.monotonic()-start)
                stamped_save(saved, value, identity)
            totals[key] += int((value["voted"] == y[idx]).sum())
            print(f"b{i:02d}", key, int((value["voted"] == y[idx]).sum()), "/", len(idx),
                  round(value["seconds"], 2), "s", flush=True)
        states[rank] = torch.cuda.get_rng_state()
        totals["n"] += len(idx)
        print(variant, totals, "session", round(time.monotonic()-t0, 2), "s", flush=True)
        atomic_json(path/"counts.json", totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("dc200", "u100", "u200", "shift200", "empty200", "nojumps200"),
                        default="dc200")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--until", type=int, default=16, help="Stop after this many complete batches")
    parser.add_argument("--smoke", action="store_true", help="Separate timing and pipeline check only")
    parser.add_argument("--eager", action="store_true", help="No CUDA graph, same computation")
    args = parser.parse_args()
    with evaluation_arithmetic("strict_fp32") as policy:
        evaluate(args, p.device(), policy)


if __name__ == "__main__":
    main()
