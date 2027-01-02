"""Check the frozen likelihood model against a zero-delta predictor, by time and training condition."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from ...common.artifacts import atomic_json
from ...common.evaluation.arithmetic import evaluation_arithmetic
from . import pairs, train, network
from ..aaopt_puriflow import report, protocol


@torch.no_grad()
def probe(dataset, device):
    bank, manifest = pairs.load(dataset, "val", device)
    model, meta = train.load_best(dataset, device)
    folder = pairs.folder(dataset)
    run = pairs.sar.read_json(folder / "training.json")
    if not run["stopped"] or run["best_sha"] != meta["sha256"]:
        raise ValueError("Use a completed, bound training run")
    settings = meta["identity"]["settings"]
    table = network.schedule(device)
    selection = train.validate(model, table, bank, settings)
    for k in ("uniform", "window"):
        if abs(selection[k]["eps_mse"]-meta["scores"][k]["eps_mse"]) > 1e-5:
            raise ValueError("Validation replay changed unexpectedly")
    model.eval()
    out = protocol.DOC / dataset
    out.mkdir(parents=True, exist_ok=True)
    records = []
    seed = settings["validation_seed"]+100
    n = min(bank.size(1), settings["validation_count"])
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.randperm(bank.size(1), device=device, generator=generator)[:n]
    noise = torch.randn((n, *bank.shape[2:]), device=device, generator=generator)
    # Each example sees all six conditions. Resample validation IDs jointly.
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=2000)
    by_t = {}
    for i, cond in enumerate(("clean", *pairs.TYPES)):
        target = bank[i, ids]
        for t in sorted({0, 75, 250, 300, 349, 500, *range(10, 201, 10)}):
            t_batch = torch.full((n,), t, dtype=torch.long, device=device)
            z = network.corrupt(target, t_batch, noise, table)
            eps = torch.cat([model(x, times) for x, times in
                             zip(z.split(16), t_batch.split(16), strict=True)])
            a, b = table[t].float()
            estimate = (z-b*eps)/a
            def rms(x):
                return float(x.double().square().mean().sqrt())
            error, zero = rms(estimate-target), rms(target)
            err2 = (estimate-target).double().square().mean((1, 2, 3)).cpu().numpy()
            mag2 = target.double().square().mean((1, 2, 3)).cpu().numpy()
            by_t.setdefault(t, []).append((err2, mag2))
            if zero == 0:
                low, high = None, None
            else:
                low, high = np.quantile((counts @ err2)/(counts @ mag2), [.025, .975])
            records.append(dict(condition=cond, t=t, n=n, alpha=float(a), sigma=float(b),
                                eps_rmse=rms(eps-noise), eps_zero=rms(z/b-noise),
                                target_rmse=zero*127.5, predict_rmse=error*127.5,
                                relative_mse=None if zero == 0 else (error/zero)**2,
                                ratio_low=low, ratio_high=high, estimate_rms=rms(estimate)*127.5,
                                cos=None if zero == 0 else float(torch.nn.functional.cosine_similarity(
                                    estimate.flatten(1), target.flatten(1)).mean())))
    aggregate = []
    for t, values in by_t.items():
        err, mag = np.asarray(values).mean(0)
        low, high = np.quantile((counts @ err)/(counts @ mag), [.025, .975])
        aggregate.append(dict(t=t, n=n, conditions=len(values), relative_mse=float(err.mean()/mag.mean()),
                              low=low, high=high))
    report.store(out / "validation_by_time.csv", records)
    report.store(out / "validation_balanced.csv", aggregate)
    for key in ("uniform", "window"):
        print(dataset, meta["step"], key, selection[key]["eps_mse"], selection[key]["zero_eps_mse"])
    print("relative MSE", [(r["condition"], round(r["relative_mse"], 4)) for r in records
                            if r["t"] == 250 and r["condition"] != "clean"])
    atomic_json(out / "training.json", dict(**run, pairs=manifest, selected=meta["step"],
                                            replay=selection, probe_seed=seed, probe_n=n,
                                            probe_indices=ids.cpu().tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mstar", "cifar10"))
    args = parser.parse_args()
    with evaluation_arithmetic("strict_fp32"):
        probe(args.dataset, pairs.rgb.only_device())
