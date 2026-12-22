"""Frozen out-of-pilot tests of budget, source, DDIM noise and VP endpoint transfer."""
import argparse
import csv
import random
import time
from pathlib import Path

import torch

from collect_transport_full import (
    DEFAULT, PROTOCOL, DiffusionPurifier, MstarStandardAttackInputs, atomic_json,
    file_hash, json_hash, load_classifier, load_diffusion, make_dataset, observe, read,
    resolve_path, save,
)
from fit_transport_full import load_models
from score_transport_full import evaluate_batch, threshold
from advpur.methods.diffpure.sde import SDEPurifier


def cohort(ds, excluded):
    rng = random.Random(9416)
    groups = [[i for i, r in enumerate(ds.records)
               if r["class"] == cls and r["output"] not in excluded] for cls in ds.classes]
    for group in groups:
        rng.shuffle(group)
    return [group[j] for j in range(20) for group in groups]


def setup(out, device):
    spec = read(out / "protocol.json")
    cfg = spec["config"]
    ds = make_dataset(cfg, "test")
    if spec["splits"]["test"] != ds.content_sha256:
        raise ValueError("Changed test data")
    classifier, info = load_classifier(spec["classifier"]["path"], device, expected_classes=ds.classes)
    model, process, mi = load_diffusion(cfg, device)
    if (info["sha256"], mi["sha256"]) != (spec["classifier"]["sha256"], spec["model"]["sha256"]):
        raise ValueError("Unexpected weights")
    pur = DiffusionPurifier(model, process, cfg["diffusion"]["model"], cfg["purification"]).eval()
    indices = cohort(ds, set(read(PROTOCOL)["test"]["ids"]))
    return spec, ds, indices, pur, classifier, load_models(out, spec, device)


def archives(spec, ds, mobile):
    root = spec["cache"]["path"]
    archives = {}
    for name, source, budget, identity in (
        ("res8", "resnet18", 8, spec["classifier"]),
        ("res4", "resnet18", 4, spec["classifier"]),
        ("mob8", "mobilenet_v1", 8, {"architecture": "mobilenet_v1_gray_mstar",
                                     "sha256": file_hash(resolve_path(mobile))}),
    ):
        cases = []
        for original in spec["config"]["attacks"]:
            alg = original["algorithm"]
            case = dict(original, name=name+"_"+alg, epsilon=budget/255,
                        cache_group=f"{source}/{alg}_{budget}_255")
            if alg == "pgd":
                case["step_size"] = budget/4/255
            cases.append(case)
        archives[name] = MstarStandardAttackInputs(root, ds, cases, identity)
    return archives


@torch.no_grad()
def run(out, device, mobile, vp):
    spec, ds, indices, pur, clf, models = setup(out, device)
    caches = archives(spec, ds, mobile)
    stage = "vp" if vp else "transfer"
    folder = out / stage
    folder.mkdir(exist_ok=True)
    protocol = dict(source=json_hash(spec), ids=[ds.records[i]["output"] for i in indices],
                    cache={name: c.provenance for name, c in caches.items()},
                    seed=9416, noise=9417, probe=9418, brownian_start=9419, stage=stage,
                    code=file_hash(Path(__file__)), models=read(out / "models/training.json"))
    if vp:
        sampling = dict(spec["config"]["purification"], sampler="sde", noise_steps=120,
                        sampling_steps=120)
        sampling["sde"] = dict(sampling["sde"], gradient="direct", use_bm=True)
        protocol["sampling"] = sampling
        sde = SDEPurifier(pur.model, pur.model_config, sampling).eval()
    atomic_json(folder / "protocol.json", protocol)
    cutoffs = threshold(models, out, spec, device)
    rows = []
    start = time.monotonic()
    for j in range(0, len(indices), 10):
        images, labels, keys = zip(*(ds[i] for i in indices[j:j+10]))
        x, y = torch.stack(images).to(device), torch.tensor(labels)
        fields = [torch.randn(x.shape, device=device,
                              generator=torch.Generator(device=device).manual_seed(seed+100*j))
                  for seed in (9417, 9418)]
        path = folder / f"{j:04d}.pt"
        digest = path.with_suffix(".json")
        if path.exists() and digest.exists() and read(digest) == [json_hash(protocol), file_hash(path)]:
            batch = torch.load(path, map_location="cpu", weights_only=True)
        else:
            views = {"clean": x}
            for key, cache in caches.items():
                if vp and key != "res8":
                    continue
                for route in cache.arrays:
                    views[route] = cache.batch(route, x, y, keys)
            batch = dict(ids=keys, labels=y, views={})
            if vp:
                paired = torch.load(out / "transfer" / path.name, map_location="cpu", weights_only=True)
                if paired["ids"] != keys:
                    raise ValueError("DDIM and VP cohorts differ")
            for key, image in views.items():
                if vp:
                    ref = paired["views"][key]
                    if not torch.equal(ref["x"], image.cpu()):
                        raise ValueError("Cross-sampler input mismatch")
                    z = sde(image, noise=fields[0], brownian_entropy=9419+100*j)
                    batch["views"][key] = dict(x=ref["x"], z=z.clamp(0, 1).cpu(), q=ref["q"])
                else:
                    batch["views"][key] = observe(pur, image, *fields)
            save(path, batch)
            atomic_json(digest, [json_hash(protocol), file_hash(path)])
        rng = torch.Generator().manual_seed(8501+j)
        rows.extend(evaluate_batch(clf, models, batch, stage, cutoffs, device, rng))
        print(stage, j+10, round(time.monotonic()-start, 1),
              torch.cuda.max_memory_reserved(device)/2**20, flush=True)
    tmp = folder / "results.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / f"{stage}.csv")
    atomic_json(out / f"{stage}.json", dict(sha256=file_hash(out / f"{stage}.csv"),
                protocol=json_hash(protocol), thresholds=cutoffs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--mobile", required=True)
    parser.add_argument("--vp", action="store_true")
    parser.add_argument("--output", default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(.05, args.device)
    run(resolve_path(args.output), args.device, args.mobile, args.vp)
