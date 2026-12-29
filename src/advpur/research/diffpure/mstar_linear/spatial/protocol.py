"""Pinned linear MSTAR subsets and identities. Evaluation never writes to the attack archive."""
from __future__ import annotations

import csv
from pathlib import Path

import torch

from .....common.artifacts import file_hash, json_hash
from .....common.config import resolve_path
from .. import first_geometry as fg, inference, readout, resources
from ..resources import Chips, read_json, tensor_digest

DOC = inference.RECORDS.parent/"spatial"
RESULTS = DOC/"results"
FOLDER = "spatial_v1"
BATCH = 10
SPLIT_SEED = 30120
FIELD_SEEDS = {"train": 30500, "cal": 31500, "dev": 32500, "test": 33500}
FIELD_OFFSET = 18000


def root(cfg):
    return resolve_path(cfg["linear_retraining"]["output"])/FOLDER


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sample(labels, seed, per_class=10, exclude=None):
    """Interleave labels for same-class donor controls, without using any model scores."""
    generator = torch.Generator().manual_seed(seed)
    valid = torch.ones(len(labels), dtype=torch.bool)
    if exclude is not None:
        valid[exclude] = False
    choices = []
    for i in range(10):
        ids = torch.where(valid & (labels == i))[0]
        if len(ids) < per_class:
            raise ValueError("Insufficient distinct examples")
        choices.append(ids[torch.randperm(len(ids), generator=generator)[:per_class]])
    return torch.stack(choices, 1).flatten()


def subset(full, ids):
    return Chips(full.clean[ids], full.labels[ids], [full.ids[i] for i in ids],
                 full.fingerprint, full.observed[ids])


def development(cfg):
    report = read_json(inference.RECORDS/"training.json")
    path = resolve_path(report["pair_file"])
    pair = read_json(path.with_name("manifest.json"))
    recipe = pair["recipe"]
    data = resources.read_chips(cfg)
    if (cfg["profile"] != "benchmark" or report["version"] != resources.VERSION
            or recipe["manifest"] != resources.MANIFEST or recipe["classifier"] != resources.READER
            or recipe["attack"] != cfg["linear_retraining"]["attack"] or recipe["profile"] != cfg["profile"]
            or recipe["splits"] != {k: v.fingerprint for k, v in data.items()}
            or not pair["sha256"] == report["pairs"] == file_hash(path)):
        raise ValueError("Unverified linear training or validation pairs")
    resources.check_pairs(data, recipe, torch.load(path, map_location="cpu", weights_only=True))
    ids = fg.subset(data["train"].labels)
    cal = sample(data["train"].labels, SPLIT_SEED, exclude=ids)
    val = sample(data["val"].labels, SPLIT_SEED+1)
    splits = dict(train=subset(data["train"], ids), cal=subset(data["train"], cal), dev=subset(data["val"], val))
    if len({i for part in splits.values() for i in part.ids}) != sum(map(len, splits.values())):
        raise ValueError("Overlapping samples")
    previous = read_json(inference.RECORDS/"first_geometry/protocol.json")
    meta = previous["protocol"]
    sweep = read_json(inference.RECORDS/"first_geometry/sweep.json")
    if (sweep["original"] != previous["sha256"] or meta["train_ids"] != json_hash(splits["train"].ids)
            or meta["weights"] != report["stages"]["shared"]["sha256"] or meta["paired_train"] != report["pairs"]
            or report["stages"]["shared"]["step"] != 25000 or not -1 < sweep["training_gain"] < 0):
        raise ValueError("The coefficient was calibrated on a different experiment")
    identity = dict(dataset=resources.VERSION, manifest=resources.MANIFEST, model=meta["weights"],
                    reader=resources.READER, pairs=report["pairs"], training_gain=sweep["training_gain"],
                    splits={k: dict(count=len(v), ids=json_hash(v.ids), tensors=tensor_digest(
                        [v.clean, v.observed, v.labels])) for k, v in splits.items()},
                    seed=fg.SAMPLE_SEED, split_seed=SPLIT_SEED, field_seeds=FIELD_SEEDS,
                    batch=BATCH, independent_offset=FIELD_OFFSET, torch=str(torch.__version__))
    return splits, identity


def fields(images, split, device):
    """Two independent fields per example. Training and test streams never overlap."""
    return [readout.fields(images, FIELD_SEEDS[split]+add, BATCH, device) for add in (0, FIELD_OFFSET)]


def source_hashes(*files):
    return {Path(p).name: file_hash(p) for p in files}
