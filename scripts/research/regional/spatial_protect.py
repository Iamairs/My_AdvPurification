"""Validation-only selection and fixed comparisons for structural protection."""

import csv
import itertools
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_screen import validation
from adaptive_stats import paired
from spatial_anchor import locked, manifest_path, reload_images
from spatial_fit import fit_dir, load_evidence
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.protection import MODES, Corrections


def candidates():
    return {"anchor": {}} | {
        f"{mode}_{power}_{strength}": {
            "mode": mode,
            "power": power,
            "strength": strength,
        }
        for mode, power, strength in itertools.product(MODES, [1, 4, 16], [0.5, 1.0])
    }


def controls(selection):
    result = {"anchor": {}}
    for name in selection["chosen"].values():
        rule = selection["methods"][name]
        if name in result:
            continue
        result[name] = rule
        for layout in ("shift", "mean", "rms", "bright", "intensity"):
            result[f"{name}_{layout}"] = dict(rule, location=layout)
        if rule["mode"].startswith("joint"):
            for a_mode in ("none", "full", "shift", "mean"):
                result[f"{name}_a_{a_mode}"] = dict(rule, a_mode=a_mode)
    return result


def validate(df, meta):
    keys = ["seed", "sample", "view", "method"]
    columns = ["seeds", "ids", "views", "methods"]
    wanted = pd.MultiIndex.from_product([list(meta[k]) for k in columns], names=keys)
    observed = df.set_index(keys)
    if (
        observed.index.has_duplicates
        or len(df) != len(wanted)
        or len(wanted.difference(observed.index))
        or not np.isfinite(observed.to_numpy()).all()
        or (df.pred != df[[f"logit_{i}" for i in range(10)]].to_numpy().argmax(1)).any()
        or df.groupby("sample").label.nunique().max() != 1
    ):
        raise ValueError("Invalid protected observations")


def score(df, stage):
    if stage not in ("validation", "repeat"):
        raise ValueError("No selection on test")
    keys = ["method", "seed", "sample"]
    columns = {}
    for clf, pred in [("new", "pred"), ("old", "old_pred")]:
        wide = df.assign(success=df.label == df[pred]).pivot(
            index=keys, columns="view", values="success"
        )
        for v in ("clean", "half", "pgd10"):
            columns[f"{clf}_{v}"] = wide[v]
        for v in ("half", "pgd10"):
            columns[f"{clf}_both_{v}"] = wide[v] & wide.clean
    table = pd.DataFrame(columns)
    table["score"] = table.filter(like="_both_").mean(axis=1)
    metrics = df.pivot(
        index=keys,
        columns="view",
        values=["asc_cos", "asc_mse", "mse", "rms", "weight"],
    )
    metrics.columns = ["_".join(k) for k in metrics.columns]
    table = table.join(metrics)
    return table


def choose(sub, df, meta):
    if meta["stage"] != "validation":
        raise ValueError("Only calibration on the old validation split is allowed")
    tab = score(df, meta["stage"]).groupby("method").mean()
    baseline = tab.loc["anchor"]
    non_anchor = tab.drop(index="anchor")
    useful = non_anchor[non_anchor.asc_cos_pgd10 >= baseline.asc_cos_pgd10 + 0.05]
    chosen = {}
    if len(useful):
        chosen["paired"] = useful.sort_values(
            ["score", "asc_cos_pgd10"], ascending=False
        ).index[0]
    cols = ["score"] + [
        f"{clf}_{view}" for clf in ("old", "new") for view in ("clean", "half", "pgd10")
    ]
    safe = non_anchor[(non_anchor[cols] >= baseline[cols] - 0.0025).all(axis=1)]
    safe = safe[safe.asc_cos_pgd10 > baseline.asc_cos_pgd10]
    if len(safe):
        chosen["preserve"] = safe.sort_values(
            ["asc_cos_pgd10", "score"], ascending=False
        ).index[0]
    frozen = {
        k: meta[k]
        for k in ("methods", "net", "anchor", "lock", "source_classifier", "classifier")
    }
    frozen.update(chosen=chosen, predictions=file_hash(sub / "pred.csv"))
    record(sub / "selection.json", frozen)
    print("chosen", chosen, flush=True)


def report(df, meta, sub, base):
    validate(df, meta)
    quality = df.groupby(["method", "view"])[
        ["asc_cos", "asc_mse", "mse", "rms", "weight", "edit"]
    ].mean()
    quality.to_csv(sub / "quality.csv")
    if meta["stage"] in ("validation", "repeat"):
        table = score(df, meta["stage"])
        table.groupby(["method", "seed"]).mean().to_csv(sub / "seeds.csv")
        result = table.groupby("method").mean().sort_values("score", ascending=False)
        result.to_csv(sub / "accuracy.csv")
        print(
            result[
                [
                    "score",
                    "new_clean",
                    "new_pgd10",
                    "old_clean",
                    "old_pgd10",
                    "asc_cos_pgd10",
                    "rms_pgd10",
                ]
            ]
            .round(4)
            .to_string(),
            flush=True,
        )
        if meta["stage"] == "validation":
            choose(sub, df, meta)
            return
    table = df.assign(correct=(df.label == df.pred).astype(int)).pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )
    table["all"] = table.min(axis=1)
    table.groupby(["method", "seed"]).sum().to_csv(sub / "counts.csv")
    result = 100 * table.groupby("method").mean()
    result.to_csv(sub / "new_accuracy.csv")
    if meta["stage"] == "primary":
        print(result.round(2).to_string(), flush=True)
    if len(meta["methods"]) > 1:
        pairs = [(key, "anchor") for key in list(meta["methods"])[1:]]
        for key in set(meta["chosen"].values()):
            pairs.extend(
                (key, other) for other in meta["methods"] if other.startswith(key + "_")
            )
        angles = (
            pd.read_csv(base / "azimuths.csv", index_col="sample")
            if meta["stage"] == "primary"
            else None
        )
        paired(table, pairs, angles).to_csv(sub / "paired.csv", index=False)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    stage = cfg.get("anchors", {}).get("stage", cfg["comparison"]["stage"])
    s, base, path, seeds, source, orig, lock = locked(cfg, stage)
    _, root = fit_dir(cfg)
    out = root / "protection"
    sub = out / stage
    sub.mkdir(parents=True, exist_ok=True)
    net, digest = load_evidence(cfg)
    source_classifier = None
    if stage == "primary":
        clf, views, y, ids, meta = inputs(cfg, stage)
        old = None
    else:
        classifiers, views, y, ids, meta = validation(cfg)
        clf, old = classifiers["target"], classifiers["source"]
        source_classifier = meta["source"]
        views["half"] = torch.lerp(views["clean"], views["pgd10"], 0.5)
    if (
        list(ids) != orig["ids"]
        or list(views) != orig["views"]
        or lock["classifier"] != meta["classifier"]
    ):
        raise ValueError("Changed deployment inputs")
    heat, heat_hash = references(cfg, meta["split"], ids)
    if heat_hash != orig["labels_sha256"]:
        raise ValueError("Changed reference")
    methods = candidates()
    chosen = {}
    if stage != "validation":
        selection = read(out / "validation" / "selection.json")
        if (
            selection["predictions"] != file_hash(out / "validation" / "pred.csv")
            or selection["methods"] != methods
            or selection["anchor"] != s["anchor"]
            or selection["lock"] != lock
            or selection["net"] != digest
            or selection["classifier"] != meta["classifier"]
            or (old is not None and selection["source_classifier"] != source_classifier)
        ):
            raise ValueError("Changed calibration")
        methods = controls(selection)
        chosen = selection["chosen"]
    meta.update(
        methods=methods,
        stage=stage,
        seeds=seeds,
        ids=list(ids),
        views=list(views),
        chosen=chosen,
        anchor=s["anchor"],
        lock=lock,
        net=digest,
        reference_sha256=heat_hash,
        source_classifier=source_classifier,
        anchors={str(k): file_hash(manifest_path(path, k)) for k in seeds},
    )
    if (sub / "protocol.json").exists() and read(sub / "protocol.json") != meta:
        raise ValueError("Different run in this folder")
    record(sub / "protocol.json", meta)
    if not (sub / "pred.csv").exists():
        partial = sub / "pred.pending"
        batch = orig["batch"]
        start = time.monotonic()
        with partial.open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "seed",
                    "sample",
                    "view",
                    "method",
                    "label",
                    "pred",
                    "old_pred",
                    "rms",
                    "weight",
                    "mse",
                    "edit",
                    "asc_cos",
                    "asc_mse",
                ]
                + [f"logit_{i}" for i in range(10)]
            )
            for seed in seeds:
                images, info = reload_images(cfg, stage, seed, ids)
                if info["lock"] != lock or info["source_protocol"] != file_hash(
                    source / "protocol.json"
                ):
                    raise ValueError("Different anchor source")
                for i in range(0, len(ids), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    h = heat[sl].cuda()
                    label = y[sl].cuda()
                    for view, xs in views.items():
                        x = xs[sl].cuda()
                        z = images[view][sl].cuda()
                        corrections = Corrections(x, z, net(x))
                        stats = []
                        for method, rule in methods.items():
                            v, w = (
                                corrections.apply(**rule)
                                if rule
                                else (z, torch.zeros_like(z))
                            )
                            logits = clf(v)
                            pred = logits.argmax(1)
                            legacy = (
                                old(v).argmax(1)
                                if old is not None
                                else torch.full_like(label, -1)
                            )
                            a = measures(v, x, ref, h, w, w.mean((1, 2, 3)))
                            vals = torch.stack(
                                [
                                    label,
                                    pred,
                                    legacy,
                                    255 * (v - z).square().mean((1, 2, 3)).sqrt(),
                                    w.mean((1, 2, 3)),
                                    a["mse"],
                                    a["edit"],
                                    a["asc_cos"],
                                    a["asc_mse"],
                                ],
                                1,
                            )
                            stats.append(torch.cat([vals, logits], 1))
                        for method, rows in zip(
                            methods, torch.stack(stats).tolist(), strict=True
                        ):
                            for sid, row in zip(ids[sl], rows, strict=True):
                                writer.writerow(
                                    [
                                        seed,
                                        sid,
                                        view,
                                        method,
                                        *map(int, row[:3]),
                                        *row[3:],
                                    ]
                                )
                    f.flush()
                    print(
                        stage,
                        seed,
                        min(i + batch, len(ids)),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
        partial.replace(sub / "pred.csv")
    df = pd.read_csv(sub / "pred.csv")
    report(df, meta, sub, base)


if __name__ == "__main__":
    main()
