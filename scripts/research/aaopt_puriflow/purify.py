"""Purify a PNG or replay an archived source ID using the exact evaluation batch and noise."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.common.models.classifier import load_classifier
from advpur.research.aaopt_puriflow import experiment as e, protocol as p, transfer


def read_image(path, dataset):
    size, mode = (32, "RGB") if dataset == "cifar10" else (128, "L")
    with Image.open(path) as image:
        if image.mode != mode or image.size != (size, size) or image.format != "PNG":
            raise ValueError(f"Expected a {mode} {size}x{size} PNG at native resolution")
        array = np.asarray(image).copy()
    x = torch.from_numpy(array).reshape(size, size, -1).permute(2, 0, 1)
    return x.unsqueeze(0).contiguous().float() / 255


def load_reader(dataset, device):
    cfg = p.r.configuration(dataset)
    fp = dataset_fingerprint(make_dataset(cfg, "val", full=True))
    spec = cfg["classifier"]
    reader, info = load_classifier(spec["checkpoint"], device, fp["classes"], expected_data=fp, settings=spec)
    if info["sha256"] != cfg["resources"]["classifier_sha256"]:
        raise ValueError("Unexpected reader")
    return reader, fp["classes"], info["sha256"]


@torch.no_grad()
def run(args, device):
    ds, name = args.dataset, args.method
    pipe = p.Pipeline(ds, device)
    key, provenance = transfer.build(pipe, name)
    if "perturbation" in provenance and not p.r.sar.read_json(p.pairs.folder(ds)/"training.json")["stopped"]:
        raise ValueError("The training run is not finalized")
    if args.image:
        if args.route != "clean":
            raise ValueError("Use --route only with --index")
        path = resolve_path(args.image)
        images = read_image(path, ds)
        reader, classes, sha256 = load_reader(ds, device)
        item = dict(source=path.name, file_sha256=file_hash(path))
        seed, j = args.seed, 0
    else:
        study = p.r.load(ds, device)
        reader, classes, sha256 = study.reader, study.audit["classes"], study.audit["sha256"]
        if args.index not in range(len(study.ids)):
            raise ValueError("Invalid source row")
        bs = p.batch(transfer.METHODS[name])
        offset = args.index//bs*bs
        images = study.images[args.route][offset:offset+bs]
        seed, j = args.seed+offset, args.index-offset
        item = dict(source=study.ids[args.index], route=args.route, index=args.index,
                    true_class=classes[study.labels[args.index].item()])
    x = images.to(device)
    y = pipe(key, x, seed).clamp(0, 1)
    if not torch.isfinite(y).all() or y.shape != x.shape:
        raise ValueError("Invalid purification")
    before, after = reader(x).argmax(1)[j].item(), reader(y).argmax(1)[j].item()
    if args.index is not None and args.seed == p.settings()["seed"]:
        local = e.path_for(ds, name, args.route)
        if local.exists():
            from advpur.research.aaopt_puriflow.report import payload
            cache, _ = payload(ds, p.record(study), name, args.route)
            torch.testing.assert_close(y[j].cpu(), cache["image"][args.index], rtol=0, atol=1e-6)
            item.update(verified_against_archive=True)
    out = resolve_path(args.output)
    if out.suffix.lower() != ".png" or out.exists() or out.with_suffix(".json").exists():
        raise ValueError("Choose a new PNG output and sidecar location")
    out.parent.mkdir(parents=True, exist_ok=True)
    pixels = (255*y[j].permute(1, 2, 0)).round().byte().cpu().numpy()
    Image.fromarray(pixels.squeeze(-1) if pixels.shape[2] == 1 else pixels).save(out)
    item.update(dataset=ds, method=name, actual_seed=seed, batch=len(x), weights=provenance,
                reader=sha256, before=classes[before], after=classes[after],
                fp32_sha256=p.r.digest([y[j]]), png_sha256=file_hash(out))
    atomic_json(out.with_suffix(".json"), item)
    print(ds, name, item["before"], "->", item["after"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    parser.add_argument("method", choices=list(transfer.METHODS))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image")
    group.add_argument("--index", type=int)
    parser.add_argument("--route", choices=p.ROUTES, default="clean")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=p.settings()["seed"])
    args = parser.parse_args()
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(args, p.r.rgb.only_device())
