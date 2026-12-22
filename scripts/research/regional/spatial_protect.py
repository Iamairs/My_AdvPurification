"""Validation-only selection and fixed comparisons for structural protection."""

import itertools

import numpy as np
import pandas as pd
import torch
from adaptive_protocol import read
from adaptive_stats import paired
from postprocess import inputs_and_context, write_predictions
from spatial_fit import fit_dir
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
    base, meta, clf, old, views, y, heat, net = inputs_and_context(cfg, stage)
    _, root = fit_dir(cfg)
    out = root / "protection"
    sub = out / stage
    sub.mkdir(parents=True, exist_ok=True)
    methods = candidates()
    chosen = {}
    if stage != "validation":
        selection = read(out / "validation" / "selection.json")
        if (
            selection["predictions"] != file_hash(out / "validation" / "pred.csv")
            or selection["methods"] != methods
            or selection["anchor"] != meta["anchor"]
            or selection["lock"] != meta["lock"]
            or selection["net"] != meta["net"]
            or selection["classifier"] != meta["classifier"]
            or (
                old is not None
                and selection["source_classifier"] != meta["source_classifier"]
            )
        ):
            raise ValueError("Changed calibration")
        methods = controls(selection)
        chosen = selection["chosen"]
    meta.update(methods=methods, chosen=chosen)
    write_predictions(cfg, sub, meta, clf, old, views, y, heat, net, Corrections)
    df = pd.read_csv(sub / "pred.csv")
    report(df, meta, sub, base)


if __name__ == "__main__":
    main()
