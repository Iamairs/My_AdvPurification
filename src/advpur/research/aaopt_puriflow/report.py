"""Reproducible, source-clustered statistics and small per-image audit tables."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ..mimicdiffusion.statistics import bootstrap, interval, paired
from . import experiment as e, protocol as p, transfer

QUALITY = ("rmse", "ssim", "edge_cos", "moved", "layer1_rel", "layer4_rel", "layer1_cos", "layer4_cos", "ce")
ROUTE_KEY = ("clean", "pgd", "fgsm", "aa", "attacks")
CONTRASTS = (
    ("aaopt_fixed", "aaopt_prior_fixed"), ("aaopt_fixed", "aaopt_zero_fixed"),
    ("aaopt_fixed", "diffpure"), ("aaopt_fixed", "puriflow"), ("aaopt_fixed", "aaopt"),
    ("aaopt_paper_fixed", "aaopt_fixed"), ("aaopt_paper_fixed", "aaopt_prior_fixed"),
    ("aaopt_paper_fixed", "aaopt_zero_paper_fixed"), ("aaopt_paper_fixed", "diffpure"),
    ("aaopt_paper_fixed", "puriflow"), ("aaopt_prior_fixed", "diffpure"),
    ("aaopt_zero_fixed", "aaopt_prior_fixed"), ("aaopt_zero_paper_fixed", "aaopt_prior_fixed"),
    ("puriflow_iosd_fixed", "iosd_fixed"), ("puriflow_iosd_fixed", "puriflow"),
    ("puriflow_iosd_fixed", "puriflow_iosd"), ("iosd_fixed", "iosd"),
    ("aaopt_fixed", "puriflow_iosd_fixed"), ("aaopt_paper_fixed", "puriflow_iosd_fixed"),
    ("puriflow", "diffpure"), ("puriflow", "cubic_sde"), ("puriflow", "mdsr"),
    ("puriflow_iosd", "iosd"), ("puriflow_iosd", "puriflow"),
    ("mdsr", "input"), ("mdsr", "cubic"), ("cubic", "input"), ("real", "input"),
    ("cubic_sde", "diffpure"), ("puriflow_aa", "puriflow"), ("real_sde", "diffpure"),
    ("real_sde", "puriflow"), ("real_sde", "cubic_sde"), ("mdsr_aa", "mdsr"),
    ("puriflow10", "diffpure10"), ("puriflow10", "cubic10"), ("real10", "diffpure10"),
    ("cubic10", "diffpure10"), ("real10", "puriflow10"), ("puriflow10", "puriflow"),
    ("aaopt", "aaopt_prior"), ("aaopt", "aaopt_zero"), ("aaopt", "diffpure"),
    ("aaopt_paper", "aaopt"), ("aaopt_paper", "aaopt_prior"), ("aaopt_paper", "aaopt_zero_paper"),
    ("aaopt_paper", "diffpure"), ("aaopt_prior", "diffpure"), ("aaopt_zero", "aaopt_prior"),
    ("aaopt_zero_paper", "aaopt_prior"), ("aaopt", "puriflow"), ("aaopt_paper", "puriflow"),
    ("aaopt", "input"), ("aaopt_paper", "input"), ("puriflow", "input"), ("diffpure", "input"),
)


def csv_text(rows):
    if not rows:
        raise ValueError("Empty table")
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("Mismatched columns")
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return s.getvalue()


def store(path, rows):
    data = csv_text(rows).encode("utf-8")
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=8, mtime=0)
    path.write_bytes(data)


def payload(ds, record, name, route):
    path = e.path_for(ds, name, route)
    meta = p.r.sar.read_json(path.with_suffix(".json"))
    ident = meta["identity"]
    expected = transfer.binding(record, name, route, ident["weights"])
    batch = e.cache.cached(path, expected)
    audit = meta["audit"]
    if (audit["n"] != 200 or audit["dataset"] != ds or audit["batch"] != p.batch(transfer.METHODS[name])
            or p.r.digest([batch["image"]]) != audit["image_sha256"]
            or p.r.digest([batch["pred"]]) != audit["pred_sha256"]
            or tuple(batch["image"].shape) != tuple(record["shape"])
            or any(t.size(0) != 200 or not torch.isfinite(t).all() for t in batch.values())
            or batch["image"].min() < 0 or batch["image"].max() > 1):
        raise ValueError("Stale images or broken batch shape")
    if name == "input" and (batch["pred"].tolist() != record["inputs"][route]["predictions"]
                             or audit["image_sha256"] != record["inputs"][route]["sha256"]):
        raise ValueError("Source decision or pixel mismatch")
    if name == "diffpure" and audit["native_max_delta"] not in (0., None):
        raise ValueError("DiffPure output is not bitwise identical to previous run")
    return batch, meta


def read_grid(dataset, names, report):
    grids, origins, digest, trajectory = {}, {}, [], []
    labels = np.asarray(report["labels"])
    ids = report["ids"]
    fields = (*QUALITY, "bright_iou") if dataset == "mstar" else QUALITY
    rows = []
    for name in names:
        outputs = []
        for j, route in enumerate(p.ROUTES):
            data, meta = payload(dataset, report, name, route)
            stamp = meta["identity"]["weights"]
            if origins.setdefault(name, stamp) != stamp:
                raise ValueError("Weights differ across attacks")
            audit = meta["audit"]
            digest.append(dict(method=name, route=route, sha256=meta["sha256"], **audit))
            raw = {k: data[k].numpy() for k in ("pred", *fields)}
            if "trace" in data:
                values = data["trace"].double().mean(0).numpy()
                if not np.allclose(values[-1, 0], np.mean(raw["rmse"]), atol=1e-4):
                    raise ValueError("Trace did not lead to saved image")
                for step, vec in enumerate(values, 1):
                    trajectory.append(dict(method=name, route=ROUTE_KEY[j], step=step,
                                           **dict(zip(e.TRACE_KEYS, vec.tolist(), strict=True))))
            raw["hit"] = raw["pred"] == labels
            for i, key in enumerate(ids):
                rows.append(dict(method=name, route=ROUTE_KEY[j], index=i, id=key, label=labels[i],
                                 pred=raw["pred"][i], **{k: raw[k][i] for k in fields}))
            outputs.append(raw)
        grids[name] = {k: np.stack([r[k] for r in outputs]) for k in outputs[0]}
    return grids, origins, digest, trajectory, rows, fields


def slices():
    return [slice(i, i+1) for i in range(4)] + [slice(1, 4)]


def summary(grids, labels, fields):
    source = grids["input"]["hit"]
    result = []
    for name, grid in grids.items():
        for key, sl in zip(ROUTE_KEY, slices(), strict=True):
            hit = grid["hit"][sl]
            clean = np.broadcast_to(source[0], hit.shape)
            eligible = clean & ~source[sl]
            result.append(dict(method=name, route=key, n=hit.size, correct=int(hit.sum()),
                               accuracy=100*hit.mean(), original_correct=int(clean.sum()),
                               lost_from_clean=int((clean & ~hit).sum()), rescued=int((~clean & hit).sum()),
                               eligible=int(eligible.sum()), recovered=int((eligible & hit).sum()),
                               all_three_correct=int(hit.all(0).sum()) if key == "attacks" else "",
                               **{k: float(grid[k][sl].mean(dtype=np.float64)) for k in fields}))
    return result


def compare(grids, labels, fields):
    conf = p.settings()["bootstrap"]
    counts = bootstrap(labels, conf["seed"], conf["draws"])
    result = []
    for name, ref in CONTRASTS:
        if name not in grids or ref not in grids:
            continue
        a, b = grids[name], grids[ref]
        for key, sl in zip(ROUTE_KEY, slices(), strict=True):
            details = paired(counts, a["hit"][sl], b["hit"][sl])
            extra = {}
            for field in ("rmse", "ssim", "edge_cos", "layer1_rel", "layer4_rel", "ce", "bright_iou"):
                if field in fields:
                    delta = interval(counts, a[field][sl].astype(float)-b[field][sl])
                    extra.update({field+"_"+k: v for k, v in delta.items()})
            result.append(dict(method=name, reference=ref, route=key, n=a["hit"][sl].size,
                               **details, **extra))
    return result


def classes(grids, report):
    labels = np.asarray(report["labels"])
    rows = []
    for name, grid in grids.items():
        for i, label in enumerate(report["classes"]):
            use = labels == i
            hit = grid["hit"][:, use]
            rows.append(dict(method=name, label=label, n=int(use.sum()), clean=int(hit[0].sum()),
                             pgd=int(hit[1].sum()), fgsm=int(hit[2].sum()), aa=int(hit[3].sum()),
                             attack_avg=100*hit[1:].mean(), all_three=int(hit[1:].all(0).sum())))
    return rows


def audit_origins(dataset, report, origins):
    baseline = p.r.sar.read_json(p.r.DOC / dataset / "cohort.json")
    if report["paired_baseline"] != json_hash(baseline) or report["sha256"] != baseline["sha256"]:
        raise ValueError("Source cohort changed")
    for group in ("vp", "prior", "perturbation"):
        hashes = [json_hash(weights[group]) for weights in origins.values() if group in weights]
        if len(set(hashes)) > 1:
            raise ValueError("Mixed priors or perturbation models")
    for name, info in origins.items():
        spec = transfer.METHODS[name]
        if spec.stage == "sde":
            sde = p.sr.settings()["sde"]
            if (info["vp"] != baseline["prior"] or
                    info["level"] != (sde["short_steps"] if spec.short else sde["steps"][dataset])):
                raise ValueError("Wrong diffusion time or prior")
        if "prior" in info and info["prior"]["sha256"] != (baseline["prior"] if dataset == "mstar" else p.edm.WEIGHT):
            raise ValueError("Wrong image optimization prior")
        if "perturbation" in info:
            index = p.r.sar.read_json(p.pairs.folder(dataset) / "training.json")
            meta = info["perturbation"]
            if (index["best_sha"] != meta["sha256"] or not index["stopped"] or meta["identity"]["smoke"]
                    or meta["identity"]["classifier"] != report["sha256"] or meta["identity"] != index["identity"]):
                raise ValueError("Wrong training checkpoint or training not complete")
        if spec.prep.startswith("mdsr") or spec.prep == "real":
            key = "real_x2" if spec.prep == "real" else "mdsr"
            if info["sr"] != p.sr.settings()[key]:
                raise ValueError("Wrong SR initializer")


def generate(dataset, partial=False):
    doc = p.DOC / dataset
    record = p.r.sar.read_json(doc / "cohort.json")
    names = sum(transfer.settings()["groups"].values(), [])
    if partial:
        names = [name for name in names if all(e.path_for(dataset, name, k).with_suffix(".json").exists()
                                                for k in p.ROUTES)]
        doc = p.root(dataset) / "preview"
        doc.mkdir(parents=True, exist_ok=True)
    data, origins, digests, trajectory, rows, fields = read_grid(dataset, names, record)
    audit_origins(dataset, record, origins)
    stats = summary(data, record["labels"], fields)
    comparisons = compare(data, record["labels"], fields)
    store(doc / "summary.csv", stats)
    if comparisons:
        store(doc / "paired.csv", comparisons)
    store(doc / "per_class.csv", classes(data, record))
    store(doc / "images.csv.gz", rows)
    store(doc / "artifacts.csv", digests)
    if trajectory:
        store(doc / "trajectory.csv", trajectory)
    atomic_json(doc / "methods.json", dict(weights=origins, cohort=json_hash(record), grid=transfer.settings(),
                                            code=p.r.rgb.code(__file__, p.__file__, e.__file__),
                                            data_sha256=file_hash(doc / "images.csv.gz")))
    print(dataset, len(names), "methods", len(rows), "observations", flush=True)
    for name in names:
        selection = [r for r in stats if r["method"] == name]
        print(name.ljust(20), " ".join("%5.2f" % r["accuracy"] for r in selection),
              "RMSE %6.2f SSIM %.4f lost %2d" % (selection[-1]["rmse"], selection[-1]["ssim"],
                                                selection[0]["lost_from_clean"]), flush=True)
    return stats, comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    generate(args.dataset, args.partial)
