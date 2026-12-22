"""Paired fixed-cache evaluation, with independent controls for both correction models."""
import argparse
import csv
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from collect_transport_full import (
    DEFAULT, atomic_json, file_hash, json_hash, load_classifier, read, resolve_path,
)
from fit_transport_full import batches, clean_data, estimate, features, load_models


def up(value):
    return F.interpolate(value, size=(128, 128), mode="bilinear", align_corners=False)


def rms(value):
    return value.flatten(1).square().mean(1).sqrt()


def threshold(models, out, spec, device):
    x, q, _ = clean_data(out, spec, "val")
    q = q.to(device)
    r = q - estimate(models, "predict", features(x).to(device), q, 6101)
    return torch.quantile(rms(r[:, -1:]).cpu(), torch.tensor([.9, .95, .99])).tolist()


def variants(models, view, cutoffs, device, rng):
    x, z, q = [view[k].to(device) for k in ("x", "z", "q")]
    f = features(x.cpu()).to(device)
    full = estimate(models, "full", f, q)
    residual = q - estimate(models, "predict", f, q, 6101)
    score = rms(residual[:, -1:])
    edits = {"full": full, "residual": -residual[:, -1:] / 255}
    perm = torch.rand(len(x), 1024, generator=rng).argsort(1).to(device)
    for name in ("full", "residual"):
        field = edits[name]
        edits[name + "_reverse"] = -field
        edits[name + "_swap"] = field.roll(1, 0)
        edits[name + "_shuffle"] = field.flatten(1).gather(1, perm).view_as(field)
    for kind in ("input", "single"):
        edits[kind] = estimate(models, kind, f, q)
    for seed in (6302, 6303):
        edits[f"full_{seed}"] = estimate(models, "full", f, q, seed)
    for gain in (.25, .5, .75, 1.25):
        edits[f"full_x{gain}"] = gain * full
    for name, lo in zip(("p90", "p95"), cutoffs[:2]):
        gate = ((score-lo)/(cutoffs[-1]-lo+1e-12)).clamp(0, 1)
        edits[name] = gate[:, None, None, None] * full
    results = {"raw": x, "ddim": z}
    results.update({k: (z + up(v)).clamp(0, 1) for k, v in edits.items()})
    return results, score


def evaluate_batch(classifier, models, batch, stage, cutoffs, device, rng):
    rows = []
    clean = batch["views"]["clean"]["x"].to(device)
    for route, view in batch["views"].items():
        methods, score = variants(models, view, cutoffs, device, rng)
        images = torch.cat(list(methods.values()))
        logits = torch.cat([classifier(chunk) for chunk in images.split(32)])
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite logits for {route}")
        pred = logits.argmax(1).view(len(methods), -1)
        edit = rms(images - methods["ddim"].repeat(len(methods), 1, 1, 1)) * 255
        error = rms(images - clean.repeat(len(methods), 1, 1, 1)) * 255
        metrics = torch.stack((pred, edit.view_as(pred), error.view_as(pred)), -1).cpu().tolist()
        for method, values in zip(methods, metrics):
            for sid, y, s, (p, diff, err) in zip(batch["ids"], batch["labels"].tolist(),
                                                 score.tolist(), values):
                rows.append(dict(stage=stage, sample=sid, route=route, method=method,
                                 label=y, prediction=int(p), correct=int(p == y),
                                 edit=diff, error=err, residual_score=s))
    return rows


@torch.no_grad()
def evaluate(out, device, stages, smoke=False):
    spec = read(out / "protocol.json")
    if not smoke and read(out / "collected.json")["protocol"] != json_hash(spec):
        raise ValueError("Unverified collection")
    classifier, info = load_classifier(spec["classifier"]["path"], device,
                                       expected_classes=spec["classifier"]["classes"])
    if info["sha256"] != spec["classifier"]["sha256"]:
        raise ValueError("Wrong classifier")
    models = load_models(out, spec, device)
    cutoffs = threshold(models, out, spec, device)
    start = time.monotonic()
    for stage in stages:
        rng = torch.Generator().manual_seed(20261223)
        dest = out / ("smoke.csv" if smoke else f"{stage}.csv")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            for i, batch in enumerate(batches(out, spec, stage)):
                rows = evaluate_batch(classifier, models, batch, stage, cutoffs, device, rng)
                if i == 0:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                if i % 40 == 0:
                    print(stage, i, round(time.monotonic()-start, 1), flush=True)
                if smoke:
                    break
        tmp.replace(dest)
        atomic_json(dest.with_suffix(".json"), dict(thresholds=cutoffs, sha256=file_hash(dest),
                    peak_mib=torch.cuda.max_memory_reserved(device)/2**20, code=file_hash(Path(__file__))))
        if smoke:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(.05, args.device)
    evaluate(resolve_path(args.output), args.device, ["test", "repeat"], args.smoke)
