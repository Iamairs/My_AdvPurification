"""Recompute all tables from per-original results. The classifier is not rerun."""
from __future__ import annotations

import csv
from dataclasses import asdict

import numpy as np
import torch

from ...common.artifacts import file_hash
from ..diffpure.mstar_linear.cross_attack import protocol as cache
from . import calibration, experiment as exp, native_edm, resources as r, response, statistics as stats, variants

SCALARS = ("rmse", "ssim", "edge_cos", "clipped", "moved", "paired_rmse", "same_prediction")
SCOPES = {"clean": [0], "attacked": [1, 2, 3], **{key: [j] for j, key in enumerate(r.ROUTES) if j}}


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def registered(dataset, full):
    data = r.sar.read_json(r.DOC / dataset / "cohort.json")
    if data["config"] != file_hash(r.CONFIG) or data["settings"] != r.plan()["test"]:
        raise ValueError("Unexpected settings")
    base = {"input": None, **exp.public_methods(dataset)}
    planned = {key: (spec, data["prior"], None) for key, spec in base.items()}
    if full:
        for k, v in variants.controls(dataset).items():
            planned[k] = (v, data["prior"], None)
        mark = r.sar.read_json(r.DOC / dataset / "stability.json")["prior"]
        for k, v in variants.equation_methods(dataset).items():
            planned[k] = (v, mark["sha256"], variants.protocol_extra(dataset, mark))
        if dataset == "cifar10" and (r.DOC / dataset / "heun.json").exists():
            planned.update(native_edm.recipes(mark))
        selection = r.DOC / dataset / "selection.json"
        if selection.exists():
            record = r.sar.read_json(selection)
            recipe = calibration.recipe(record)
            if record["selected"] != 1:
                planned[calibration.NAME] = recipe
    return data, planned


def records(data, name, recipe):
    dataset = data["dataset"]
    spec, sha, extra = recipe
    rows, files = [], {}
    for route in r.ROUTES:
        path = exp.cache_path(dataset, name, route)
        stamp = exp.identity(data, name, route, spec, sha, extra)
        values = cache.cached(path, stamp)
        files[route] = r.sar.read_json(path.with_suffix(".json"))["sha256"]
        if list(values["image"].shape) != data["shape"] or values["pred"].shape != (200,):
            raise ValueError("Missing image or prediction")
        if name == "input" and (r.digest([values["image"]]) != data["inputs"][route]["sha256"]
                                or values["pred"].tolist() != data["inputs"][route]["predictions"]):
            raise ValueError("Unpaired input")
        if spec is not None and values["trace"].shape != (200, len(exp.MONITOR), len(exp.TRACE_KEYS)):
            raise ValueError("Incomplete reverse trajectory")
        rows.append(values)
    stacked = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
    ims = stacked.pop("image")
    stacked["paired_rmse"] = (ims-ims[:1]).square().flatten(2).mean(2).sqrt()*255
    stacked["same_prediction"] = (stacked["pred"] == stacked["pred"][:1]).float()
    arrays = {k: v.numpy() for k, v in stacked.items()}
    arrays["hit"] = arrays["pred"] == np.asarray(data["labels"])[None, :]
    info = dict(prior=sha, spec=asdict(spec) if spec else None, files=files, extra=extra)
    return arrays, info, ims.numpy()


def partition(raw, counts):
    """Decompose output differences into clean drift and extra loss after changing the reference."""
    rows = []
    base = raw["diffpure"]["hit"].astype(float)
    for name, row in raw.items():
        hits = row["hit"].astype(float)
        gap = 100 * (hits - base)
        extra = gap[1:] - gap[:1]
        line = dict(method=name, reference="diffpure")
        for k, v in (("clean", gap[:1]), ("attack", gap[1:]), ("extra", extra),
                     ("drop", 100*(hits[1:]-hits[:1]))):
            line.update({k+"_"+field: val for field, val in stats.interval(counts, v).items()})
        if abs(line["attack_mean"]-line["clean_mean"]-line["extra_mean"]) > 1e-9:
            raise ValueError("Nonadditive decomposition")
        rows.append(line)
    return rows


def summarize(dataset, full=True, save=True):
    data, plan = registered(dataset, full)
    labels = np.array(data["labels"])
    raw, methods, images = {}, {}, {}
    for name, recipe in plan.items():
        raw[name], methods[name], image = records(data, name, recipe)
        if name in ("input", "public", "diffpure", calibration.NAME):
            images[name] = image
    settings = data["settings"]
    counts = stats.bootstrap(labels, settings["bootstrap_seed"], settings["draws"])
    tables = {k: [] for k in ("summary", "paired", "samples", "trajectories", "classes")}
    tables["decomposition"] = partition(raw, counts)
    tables["response_samples"], tables["response"] = [], []
    for k in ("public", calibration.NAME):
        if k not in images:
            continue
        rows, total = response.compare(data, raw, images, counts, k)
        tables["response_samples"].extend(rows)
        tables["response"].append(total)
    orig = raw["input"]["hit"]
    for name, row in raw.items():
        for scope, idx in SCOPES.items():
            hit = row["hit"][idx]
            better = row["rmse"][idx] < raw["input"]["rmse"][idx]
            before = np.broadcast_to(orig[:1], hit.shape)
            summary = dict(method=name, scope=scope,
                           **stats.outcomes(hit, before, orig[idx], better),
                           **{k: float(row[k][idx].astype(float).mean()) for k in SCALARS})
            if dataset == "mstar":
                summary["bright_iou"] = float(row["bright_iou"][idx].astype(float).mean())
            summary["clean_to_wrong"] = int((row["hit"][:1] & ~hit).sum())
            summary["wrong_to_clean"] = int((~row["hit"][:1] & hit).sum())
            tables["summary"].append(summary)
            if scope in ("clean", "attacked"):
                for j, label in enumerate(data["classes"]):
                    pick = labels == j
                    tables["classes"].append(dict(method=name, scope=scope, label=j, category=label,
                                                   n=hit[:, pick].size, correct=int(hit[:, pick].sum()),
                                                   accuracy=float(100*hit[:, pick].mean())))
            for ref in ("diffpure", "public", "vp_cubic", "edm_public", "spatial", "heun_signal"):
                if ref not in raw or ref == name:
                    continue
                paired = stats.paired(counts, hit, raw[ref]["hit"][idx])
                for metric in ("rmse", "ssim"):
                    diff = row[metric][idx].astype(float) - raw[ref][metric][idx]
                    paired.update({metric+"_"+k: v for k, v in stats.interval(counts, diff).items()})
                tables["paired"].append(dict(method=name, reference=ref, scope=scope, **paired))
            if "trace" in row:
                traces = row["trace"][idx].astype(float)
                means = traces.mean(axis=(0, 1))
                spec = plan[name][0]
                for pos, (step, values) in enumerate(zip(exp.MONITOR, means, strict=True)):
                    # All arms use pure noise until the first guidance. Compare the estimate before the update.
                    if step <= spec.first and not np.all(traces[:,:,pos,0] == row["trace"][0,:,pos,0]):
                        raise ValueError("Clean estimate changed before the first guidance")
                    changed = traces[:,:,pos,exp.TRACE_KEYS.index("sign_difference")] > 0
                    additive = name.startswith("heun_")
                    tables["trajectories"].append(dict(method=name, scope=scope, index=step,
                                                       timestep="" if additive else 999-step*10,
                                                       sigma_edm=float(native_edm.levels("cpu")[step]) if additive else "",
                                                       guided=int(spec.first <= step <= spec.last),
                                                       views=int(changed.size), sign_changed_views=int(changed.sum()),
                                                       **dict(zip(exp.TRACE_KEYS, values, strict=True))))
        for i, route in enumerate(r.ROUTES):
            for j, sid in enumerate(data["ids"]):
                fields = (*SCALARS, "bright_iou") if dataset == "mstar" else SCALARS
                tables["samples"].append(dict(method=name, route=route, id=sid, label=labels[j],
                                              pred=row["pred"][i,j], **{k: float(row[k][i,j]) for k in fields}))
    if save:
        directory = r.DOC / dataset
        for key, rows in tables.items():
            write(directory / (key + ".csv"), rows)
        exp.atomic_json(directory / "methods.json", methods)
    for item in tables["summary"]:
        if item["scope"] in ("clean", "attacked"):
            print(dataset, item["method"], item["scope"], item["correct"], item["n"],
                  *[round(item[k], 4) for k in ("accuracy", "rmse", "ssim", "clipped", "paired_rmse")], flush=True)
    return tables
