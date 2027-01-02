"""Train-only inputs for the perturbation prior, kept separate from evaluation archives."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.attacks import pgd
from ...common.config import ROOT, resolve_path
from ...common.data import dataset_fingerprint, make_dataset
from ..diffpure.cifar10_readout import protocol as rgb
from ..diffpure.mstar_linear import resources as sar

CONFIG = ROOT / "configs/research/aaopt/paired.yaml"
SPLITS = ("train", "val")
TYPES = ("linf2", "linf4", "linf8", "l2_05", "l2_10")


def plan():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def folder(dataset, smoke=False):
    return resolve_path(plan()["output"]) / dataset / ("smoke" if smoke else "matched")


def data_for(dataset, device):
    if dataset == "mstar":
        cfg = sar.configuration()
        samples = sar.read_chips(cfg)
        reader, info = sar.frozen_reader(cfg, samples, device)
        # Reuse the validated linear ResNet-18 train/val pairs. Never rewrite their metadata.
        path = resolve_path(cfg["linear_retraining"]["pairs"])
        meta = sar.read_json(path / "manifest.json")
        recipe = meta["recipe"]
        if (file_hash(path / "pairs.pt") != meta["sha256"] or recipe["classifier"] != info["sha256"]
                or recipe["manifest"] != sar.MANIFEST or recipe["attack"] != cfg["linear_retraining"]["attack"]
                or recipe["profile"] != "benchmark" or recipe["seed"] != plan()["pairs"]["seed"]):
            raise ValueError("MSTAR train pair provenance mismatch")
        sar.check_pairs(samples, recipe, torch.load(path / "pairs.pt", map_location="cpu", weights_only=True))
    elif dataset == "cifar10":
        cfg = rgb.config()
        samples = {}
        all_indices = []
        for split in SPLITS:
            ds = make_dataset(cfg, split, full=True)
            indices = [row["index"] for row in ds.records]
            all_indices.extend(indices)
            images = torch.from_numpy(ds.arrays)[indices].permute(0, 3, 1, 2).contiguous().float() / 255
            labels = torch.tensor([ds.class_to_idx[row["class"]] for row in ds.records])
            ids = [row["output"] for row in ds.records]
            for i in [0, len(ds)-1]:
                torch.testing.assert_close(images[i], ds[i][0], rtol=0, atol=0)
                if ds[i][1] != labels[i] or ds[i][2] != ids[i]:
                    raise ValueError("Bad CIFAR label or ID")
            samples[split] = sar.Chips(images, labels, ids, dataset_fingerprint(ds))
        if sorted(all_indices) != list(range(50000)):
            raise ValueError("Unexpected overlap or missing official training IDs")
        reader, info = rgb.classifier(cfg, samples["train"], device)
    else:
        raise ValueError(dataset)
    settings = plan()["datasets"][dataset]
    for split, chips in samples.items():
        n = settings[split]
        if (len(chips) != n or len(set(chips.ids)) != n or not all(i.startswith(split + "/") for i in chips.ids)
                or list(chips.clean.shape) != [n, settings["channels"], settings["size"], settings["size"]]
                or chips.fingerprint["manifest_sha256"] != cfg["resources"]["manifest_sha256"]
                or chips.fingerprint["split"] != split):
            raise ValueError("Unbound training samples")
    return samples, reader, info["sha256"]


def variants():
    p = plan()["pairs"]
    specs = [("linf", v/255) for v in p["linf_255"]] + [("l2", v) for v in p["l2"]]
    return {k: dict(norm=norm, epsilon=eps, step_size=eps/4, steps=p["steps"], eot=1,
                    restarts=1, random_start=True, loss="ce") for k, (norm, eps) in zip(TYPES, specs, strict=True)}


def verify_delta(delta, spec):
    if not torch.isfinite(delta).all() or delta.dtype != torch.float32:
        raise ValueError("Invalid training residual")
    flat = delta.flatten(1)
    radii = flat.abs().amax(1) if spec["norm"] == "linf" else flat.norm(dim=1)
    if radii.max() > spec["epsilon"] + 2e-6 or radii.max() <= 0:
        raise ValueError("Training radius or sign convention changed")
    return float(radii.mean())


def signature(dataset, smoke):
    return dict(dataset=dataset, smoke=smoke, settings=plan()["datasets"][dataset],
                pairs=plan()["pairs"], variants=variants(), source=rgb.code(__file__, pgd.__file__),
                direction="2 * (observed - clean)")


def prepare(dataset, device, smoke=False):
    start = time.monotonic()
    target = folder(dataset, smoke) / "pairs"
    samples, reader, sha = data_for(dataset, device)
    manifest = dict(binding=signature(dataset, smoke), classifier=sha, splits={})
    batch = plan()["datasets"][dataset]["pair_batch"]
    for ix, split in enumerate(SPLITS):
        data = samples[split]
        n = min(len(data), 12) if smoke else len(data)
        x, y = data.clean[:n], data.labels[:n]
        split_data = dict(count=n, ids=json_hash(data.ids[:n]), clean=sar.tensor_digest([x]),
                          manifest=data.fingerprint["manifest_sha256"], files={})
        for i, (name, spec) in enumerate(variants().items()):
            seed = plan()["pairs"]["seed"] + 100*ix + i
            path = target / f"{split}_{name}.pt"
            cached = name == "linf8" and dataset == "mstar"
            if cached:
                adv = data.observed[:n]
            else:
                torch.manual_seed(seed)
                adv = torch.cat([pgd.pgd_eot(reader, a.to(device), b.to(device), spec).cpu()
                                 for a, b in zip(x.split(batch), y.split(batch), strict=True)])
            if adv.shape != x.shape or adv.min() < 0 or adv.max() > 1:
                raise ValueError("Invalid train pair")
            magnitude = verify_delta(adv-x, spec)
            delta = 2 * (adv-x)
            sha256 = sar.save_tensor(path, delta)
            split_data["files"][name] = dict(sha256=sha256, delta=sar.tensor_digest([delta]), mean_norm=magnitude,
                                              seed=None if cached else seed, reused=cached)
            print(dataset, split, n, name, round(magnitude, 6), "reused" if cached else "built",
                  round(time.monotonic()-start, 1), "s", flush=True)
        manifest["splits"][split] = split_data
    atomic_json(target / "manifest.json", manifest)
    return manifest


def load(dataset, split, device, smoke=False):
    if split not in SPLITS:
        raise ValueError("No test access in training")
    target = folder(dataset, smoke) / "pairs"
    manifest = sar.read_json(target / "manifest.json")
    data = manifest["splits"][split]
    cfg = sar.configuration() if dataset == "mstar" else rgb.config()
    specs = plan()["datasets"][dataset]
    n = 12 if smoke else specs[split]
    if (manifest["binding"] != signature(dataset, smoke) or data["count"] != n
            or manifest["classifier"] != cfg["resources"]["classifier_sha256"]
            or data["manifest"] != cfg["resources"]["manifest_sha256"]):
        raise ValueError("Bound data recipe has changed")
    # Keep one tensor on the selected GPU. The zero option is indexed as entry zero.
    bank = torch.zeros(6, n, specs["channels"], specs["size"], specs["size"], device=device)
    for i, name in enumerate(TYPES, 1):
        path = target / f"{split}_{name}.pt"
        rec = data["files"][name]
        if file_hash(path) != rec["sha256"]:
            raise ValueError("Training pair file hash mismatch")
        delta = torch.load(path, weights_only=True, map_location="cpu")
        if sar.tensor_digest([delta]) != rec["delta"] or delta.shape != bank[i].shape:
            raise ValueError("Wrong residual tensors")
        verify_delta(delta/2, variants()[name])
        bank[i].copy_(delta)
    return bank, manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("mstar", "cifar10"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    prepare(args.dataset, rgb.only_device(), args.smoke)
