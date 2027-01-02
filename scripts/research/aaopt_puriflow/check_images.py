"""Independently replay saved predictions, fidelity and feature metrics with the true reader."""
from __future__ import annotations

import argparse

import torch

from advpur.common.artifacts import atomic_json
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.aaopt_puriflow import experiment as e, protocol as p, report, transfer


@torch.no_grad()
def replay(dataset, device):
    study = p.r.load(dataset, device)
    doc = p.DOC / dataset
    cohort = p.r.sar.read_json(doc / "cohort.json")
    if p.record(study) != cohort:
        raise ValueError("Unbound input")
    summary = {}
    for method in transfer.METHODS:
        errors = {}
        for route in p.ROUTES:
            batch, _ = report.payload(dataset, cohort, method, route)
            for i in range(0, 200, 16):
                sl = slice(i, i+16)
                image = batch["image"][sl].to(device)
                clean = study.images["clean"][sl].to(device)
                source = study.images[route][sl].to(device)
                measured = e.metrics(study, image, clean, source, study.labels[sl].to(device))
                for key in measured.keys()-{"clipped", "image"}:
                    observed = batch[key][sl]
                    diff = float((observed-measured[key].cpu()).abs().max())
                    errors[key] = max(diff, errors.get(key, 0.))
                    if diff > 1e-6 or (key == "pred" and diff):
                        raise ValueError((method, route, key, diff))
                independent = (image.double()-clean.double()).square().mean((1, 2, 3)).sqrt()*255
                delta = float((independent.cpu()-batch["rmse"][sl]).abs().max())
                errors["fp64_rmse"] = max(delta, errors.get("fp64_rmse", 0.))
                if delta > 5e-5:
                    raise ValueError("RMSE units or domain changed")
        summary[method] = errors
        print(dataset, method, "800 replayed", max(errors.values()), flush=True)
    atomic_json(doc/"replay.json", dict(dataset=dataset, classifier=cohort["sha256"],
                                        n=len(summary)*800, maximum_absolute_errors=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    args = parser.parse_args()
    with evaluation_arithmetic("strict_fp32"):
        replay(args.dataset, p.r.rgb.only_device())
