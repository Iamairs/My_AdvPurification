"""Post-hoc sensitivity of the published coefficient. Select only on held-out clean validation data."""
from __future__ import annotations

import hashlib
import math

import torch

from ...common.artifacts import json_hash
from ...common.data import make_dataset, dataset_fingerprint
from ...common.models.classifier import load_classifier
from . import experiment as exp, resources as r, sampler

SALT = "mimicdiffusion/clean-100/v1/"
RATIOS = (.125, .25, .5, 1., 2., 4., 8.)
NAME = "calibrated"


def subset(dataset):
    cfg = r.configuration(dataset)
    ds = make_dataset(cfg, "val", full=True)
    fp = dataset_fingerprint(ds)
    if fp["manifest_sha256"] != cfg["resources"]["manifest_sha256"] or fp["split"] != "val":
        raise ValueError("Wrong validation dataset")
    groups = [[] for _ in range(10)]
    for i, rec in enumerate(ds.records):
        groups[ds.class_to_idx[rec["class"]]].append(i)
    def order(i):
        return hashlib.sha256((SALT+ds.records[i]["output"]).encode("utf-8")).digest()
    groups = [sorted(v[2:], key=order) for v in groups]
    order_ids = [group[j] for j in range(10) for group in groups]
    images, labels, ids = zip(*(ds[i] for i in order_ids))
    prior = set(r.sar.read_json(r.DOC / dataset / "stability.json")["ids"])
    if (len(set(ids)) != 100 or prior.intersection(ids) or list(labels) != list(range(10))*10
            or any(not i.startswith("val/") for i in ids)):
        raise ValueError("Expected 10 other validation images per class")
    return cfg, fp, torch.stack(images), torch.tensor(labels), list(ids)


def choose(rows):
    if sorted(x["multiplier"] for x in rows) != list(RATIOS):
        raise ValueError("Incomplete sensitivity grid")
    best = min(rows, key=lambda v: (-v["correct"], v["rmse"], abs(math.log2(v["multiplier"]))))
    default = next(v for v in rows if v["multiplier"] == 1.)
    return best["multiplier"] if best["correct"] > default["correct"] else 1.


def setting(multiplier):
    if multiplier not in RATIOS:
        raise ValueError("Unregistered multiplier")
    return sampler.Guidance(rho=3000. * multiplier)


@torch.no_grad()
def calibrate(dataset, device):
    cfg, fp, xs, labels, ids = subset(dataset)
    settings = cfg["classifier"]
    net, _, sha = r.prior(dataset, device)
    reader, info = load_classifier(settings["checkpoint"], device, fp["classes"], expected_data=fp, settings=settings)
    if info["sha256"] != cfg["resources"]["classifier_sha256"] or reader.training:
        raise ValueError("Classifier mismatch")
    path = r.DOC / dataset / "selection.json"
    identity = dict(algorithm=r.rgb.code(__file__, sampler.__file__), prior=sha, reader=info["sha256"],
                    manifest=fp["manifest_sha256"], seed=71035, reference_batch=16, ids=ids, salt=SALT,
                    labels=labels.tolist(), images=r.digest([xs]), ratios=list(RATIOS))
    if path.exists():
        previous = r.sar.read_json(path)
        if previous["identity"] != identity or choose(previous["rows"]) != previous["selected"]:
            raise ValueError("Unexpected previous calibration")
        return previous
    rows = []
    for multiplier in RATIOS:
        spec = setting(multiplier)
        purify = sampler.MimicDiffusion(net, xs.size(-1), xs.size(1), spec)
        outputs, hits = [], []
        for start in range(0, len(xs), 16):
            inputs = xs[start:start+16].to(device)
            raw = purify(inputs, seed=identity["seed"] + start, raw=True)
            outputs.append(raw.cpu())
            hits.append(reader(raw.clamp(0, 1)).argmax(1).cpu())
        out, pred = torch.cat(outputs), torch.cat(hits)
        if not out.isfinite().all():
            raise ValueError("Nonfinite raw calibration image")
        rmse = (out.clamp(0, 1) - xs).square().flatten(1).mean(1).sqrt()*255
        row = dict(multiplier=multiplier, rho=spec.rho, correct=int((pred == labels).sum()), n=len(xs),
                   rmse=float(rmse.double().mean()), clip=float((out != out.clamp(0, 1)).float().mean()))
        print("development", dataset, row, flush=True)
        rows.append(dict(**row, predictions=pred.tolist(), errors=rmse.tolist()))
    record = dict(identity=identity, rows=rows, selected=choose(rows))
    exp.bind(path, record)
    return record


def recipe(record):
    if choose(record["rows"]) != record["selected"]:
        raise ValueError("Unexpected selection")
    return setting(record["selected"]), record["identity"]["prior"], {"selection": json_hash(record)}


def run(dataset, device):
    record = calibrate(dataset, device)
    print("selected", dataset, record["selected"], flush=True)
    if record["selected"] == 1.0:
        return
    study = r.load(dataset, device)
    if set(study.ids) & set(record["identity"]["ids"]):
        raise ValueError("Calibration and test IDs overlap")
    net, native, sha = r.prior(dataset, device)
    spec, expected, extra = recipe(record)
    if sha != expected:
        raise ValueError("Prior changed after calibration")
    exp.run(study, net, native, sha, {NAME: spec}, device, extra=extra)
