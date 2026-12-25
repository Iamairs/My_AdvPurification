"""Shared readers for the registered MSTAR diagnostic cohorts."""
import csv
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"trajectory_reference"))
import capture
from capture import (atomic_json, dev_data, evaluation, fetch, file_hash, gpu_memory, init, json_hash,
                     load, paths, read, save, source, tr, valid, write_rows)
from fixed_first import observations, ROUTES
from advpur.research.diffpure import trajectory_readout as ro
from advpur.research.diffpure.reference_mechanism import regression as reg

OUT = paths.ROOT/"outputs/diffpure/diagnostics/reference_mechanism_20261225"
DOC = paths.ROOT/"docs/research/diffpure/reference_mechanism/results"
SIZES = dict(train=2334, val=413, test=2425)


def begin(device="cpu", fraction=.085):
    init(device, fraction)
    torch.set_num_threads(5 if device == "cpu" else 3)
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    return source()


def sha(script):
    return file_hash(Path(script))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cached(spec):
    training = fetch(spec, "train", "clean")
    validation = {route: fetch(spec, "val", route) for route in ("clean", "pgd")}
    fixed, first = observations(spec, "test")
    valid_ids = validation["clean"]["ids"]
    ids = dict(train=training["ids"], val=valid_ids, test=fixed["ids"])
    if (len(set(sum(ids.values(), []))) != sum(SIZES.values()) or
            any(len(ids[k]) != v for k, v in SIZES.items()) or
            validation["pgd"]["ids"] != valid_ids or
            not torch.equal(validation["pgd"]["y"], validation["clean"]["y"])):
        raise ValueError("Invalid split alignment")
    stats = dict(train={"clean": training["stats"][:, 1]},
                 val={k: v["stats"][:, 1] for k, v in validation.items()}, test=first)
    y = dict(train=training["y"], val=validation["clean"]["y"], test=fixed["y"])
    return stats, training["deep"][:, 0], y, ids, training["stats"][:, 0]


def metric(head, pred, label, teacher=None):
    decision = head(pred).argmax(1)
    result = dict(n=len(label), correct=int((decision == label).sum()),
                  pct=round(100*float((decision == label).double().mean()), 4))
    if teacher is not None:
        result.update(mse=float((teacher-pred).square().mean()),
                      cosine=float(F.cosine_similarity(teacher, pred).mean()))
    return result


def cat(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def train_id(spec):
    return json_hash(dict(source=json_hash(spec), train=read(capture.OUT/"train/protocol.json")))
