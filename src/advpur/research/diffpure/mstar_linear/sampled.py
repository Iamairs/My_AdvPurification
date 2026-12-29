"""A fixed, class-balanced test sample for the linear MSTAR retraining study."""
from __future__ import annotations

import hashlib

import torch

from ....common.artifacts import json_hash
from ....common.data import dataset_fingerprint, make_dataset
from ....common.evaluation.mstar_linear_cache import LinearArchive, SUMS
from . import resources

FOLDER = "sample200_v1"
SALT = "mstar-linear/sample200/v1/"
PER_CLASS = 20
PGD = "pgd_8_255"
ATTACKS = (PGD, "fgsm_8_255", "autoattack_8_255", "cw", "deepfool")
MODELS = ("input", "shared", "native", "b0", "d1", "direct75_120", "direct75_20")


def routes(name):
    if name not in MODELS:
        raise ValueError("Unknown sampled method")
    return ("clean", *ATTACKS) if name in ("input", "shared") else ("clean", PGD)


def select_ids(archive):
    """Select without seeing model scores. Interleave classes within each batch."""
    pool = list(map(int, archive.evaluation))
    groups = [[] for _ in range(10)]
    for i in pool:
        label = int(archive.labels[i])
        if not 0 <= label < len(groups):
            raise ValueError("Invalid label")
        groups[label].append(archive.ids[i])
    if len(set(pool)) != len(pool) or min(map(len, groups)) < PER_CLASS:
        raise ValueError("Not enough distinct evaluation samples per class")
    for group in groups:
        group.sort(key=lambda sid: hashlib.sha256((SALT+sid).encode("utf-8")).digest())
    ids = [group[j] for j in range(PER_CLASS) for group in groups]
    if len(set(ids)) != 10*PER_CLASS:
        raise ValueError("Duplicate sample path")
    return ids


def cohort(cfg):
    """Select the same 200 clean chips for all attack sources, before reading predictions."""
    data = make_dataset(cfg, "test", full=True)
    archive = LinearArchive(cfg["paths"]["mstar_linear_adv"], data)
    ids = select_ids(archive)
    index = {r["output"]: i for i, r in enumerate(data.records)}
    images, labels, paths = zip(*(data[index[sid]] for sid in ids))
    clean, labels = torch.stack(images), torch.tensor(labels)
    if list(paths) != ids or not torch.equal(labels, torch.arange(10).repeat(PER_CLASS)):
        raise ValueError("Unexpected order or class balance")
    fp = dataset_fingerprint(data)
    fp.pop("root")
    fp.update(count=len(ids), sample_ids_sha256=json_hash(ids),
              content_sha256=json_hash([dict(id=sid, sha256=data.records[index[sid]]["png_sha256"]) for sid in ids]),
              archive_sha256=SUMS, evaluation_pool=len(archive.evaluation), salt=SALT,
              per_class=PER_CLASS)
    if fp["manifest_sha256"] != resources.MANIFEST or fp["dataset_version"] != resources.VERSION:
        raise ValueError("Unexpected test dataset")
    return resources.Chips(clean, labels, ids, fp), archive


def fetch(archive, chips, source, sha256, route):
    key = f"{source}/{route}"
    group = archive.group(key, sha256)
    original, adv, scores = group.fetch(chips.ids)
    if (not torch.equal(torch.from_numpy(original), chips.clean)
            or not torch.equal(torch.from_numpy(scores["labels"]), chips.labels)
            or [archive.ids[i] for i in scores["sample_ids"]] != chips.ids):
        raise ValueError(f"Unpaired attack group {key}")
    meta = group.metadata
    record = dict(group=key, attack=meta["attack"], sha256=meta["adv_sha256"], scores=meta["scores_sha256"])
    return torch.from_numpy(adv), torch.from_numpy(scores["adv_predictions"]), record


def inputs(cfg):
    """Return 200 clean chips and five cached ResNet views of exactly those chips."""
    chips, archive = cohort(cfg)
    fp = chips.fingerprint
    fp.update(source_classifier=resources.READER, attacks={})
    sources = {"clean": chips.clean}
    archived = {}
    for route in ATTACKS:
        sources[route], archived[route], fp["attacks"][route] = fetch(
            archive, chips, "resnet18", resources.READER, route)
    fp["tensors"] = {key: resources.tensor_digest([v]) for key, v in sources.items()}
    return chips, sources, archived


def settings(cfg):
    plan = cfg["linear_retraining"]["validation"]
    return dict(split="test", scope="sampled_fixed_classifier_transfer", seed=plan["seed"], batch=plan["batch"],
                draws=1, arithmetic="strict_fp32", independent_classifier=plan["independent_classifier"])
