"""Validate the locked protocols and aggregate paired observations by image."""

import numpy as np
import pandas as pd
from adaptive_protocol import read
from adaptive_screen import setup
from adaptive_stats import paired
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path

LOGITS = [f"logit_{i}" for i in range(10)]
METRICS = ["mse", "edit", "asc_mse", "asc_cos", "gate", "mean_T", "std_T"]


def validate(df, meta):
    keys = ["method", "seed", "sample", "view"]
    wanted = pd.MultiIndex.from_product(
        [meta["methods"], meta["seeds"], meta["ids"], meta["views"]], names=keys
    )
    seen = df.set_index(keys).index
    if (
        not seen.is_unique
        or not wanted.is_unique
        or len(seen) != len(wanted)
        or len(wanted.difference(seen))
        or not np.isfinite(df[LOGITS + METRICS]).all().all()
        or (df.correct != (df.pred == df.label)).any()
        or (df.pred != df[LOGITS].to_numpy().argmax(1)).any()
        or df.groupby("sample").label.nunique().max() != 1
        or df.groupby(["sample", "view"]).raw_pred.nunique().max() != 1
        or not df.gate.between(0, 1).all()
        or not df.asc_cos.between(-1.00001, 1.00001).all()
    ):
        raise ValueError("Missing, duplicated or inconsistent observations")
    low = np.where(
        df.method.str.startswith("floor_"), meta["lock"].get("minimum", 1), 1
    )
    expected = low + (meta["lock"]["high"] - low) * df.gate
    if (df.mean_T - expected).abs().max() > 0.001:
        raise ValueError("Inconsistent time budgets")
    if "gate_groups" in meta:
        groups = df.method.map(meta["gate_groups"])
        if groups.isna().any() or (df.loc[groups == "fixed", "gate"] != 1).any():
            raise ValueError("Unknown gate group or changed fixed gate")
        grouped = df.groupby(["sample", "view", groups]).gate
    else:
        dynamic = df[~df.method.isin(["fixed", "fixed_attention"])]
        grouped = dynamic.groupby(["sample", "view"]).gate
    if (grouped.max() - grouped.min()).abs().max() > 1e-5:
        raise ValueError("Different gate between spatial policies")
    if {"attention", "shift"}.issubset(meta["methods"]):
        spread = df.pivot(
            index=["sample", "seed", "view"], columns="method", values="std_T"
        )
        if (spread.attention - spread["shift"]).abs().max() > 1e-4:
            raise ValueError("Shift does not preserve spatial dispersion")


def compare_pairs(methods):
    pairs = [("uniform", "fixed"), ("attention", "uniform"), ("attention", "fixed")]
    if "fixed_attention" in methods:
        pairs.extend([("fixed_attention", "fixed"), ("attention", "fixed_attention")])
    for ref in ("shift", "center", "structure", "joint"):
        if ref in methods:
            pairs.extend([("attention", ref), (ref, "uniform")])
    if "floor_uniform" in methods:
        pairs.extend(
            [
                ("floor_uniform", "uniform"),
                ("floor_attention", "attention"),
                ("floor_attention", "floor_uniform"),
                ("floor_attention", "fixed"),
            ]
        )
    return pairs


def evaluate(frame, meta, angles, out, stem):
    table = frame.pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )[meta["views"]]
    if "clean" in meta["views"]:
        table["all"] = table.min(axis=1)
    per_seed = table.groupby(["method", "seed"]).sum()
    per_seed["n"] = len(meta["ids"])
    per_seed.to_csv(out / f"{stem}_counts.csv")
    accuracy = table.groupby("method").mean() * 100
    accuracy.to_csv(out / f"{stem}_accuracy.csv")
    comparison = paired(table, compare_pairs(meta["methods"]), angles)
    comparison.to_csv(out / f"{stem}_paired.csv", index=False)
    groups = [
        table.index.get_level_values("method"),
        table.index.get_level_values("sample").str.split("/").str[1].rename("class"),
    ]
    table.groupby(groups).mean().to_csv(out / f"{stem}_classes.csv")
    print(stem, accuracy.round(3).to_string())
    if "all" in table.columns:
        print(comparison[comparison.view == "all"].round(3).to_string(index=False))
    return table


def summarize(cfg, stage):
    _, root = setup(cfg)
    sub = root / stage
    meta = read(sub / "protocol.json")
    lock = read(root / "selection.json")
    if "minimum" in meta["lock"]:
        extra = read(root / "floor" / "selection.json")
        lock.update(minimum=extra["floor"], floor_sha256=extra["selection_sha256"])
    if meta["stage"] != stage or meta["lock"] != lock:
        raise ValueError("Wrong frozen configuration")
    df = pd.concat(
        [pd.read_csv(sub / f"pred_{seed}.csv") for seed in meta["seeds"]],
        ignore_index=True,
    )
    validate(df, meta)
    out = sub / "summary"
    out.mkdir(exist_ok=True)
    raw = df.drop_duplicates(["sample", "view"]).copy()
    raw["correct"] = raw.raw_pred == raw.label
    raw.groupby("view").correct.agg(["size", "sum", "mean"]).to_csv(out / "raw.csv")
    angles = None
    if stage in ("primary", "extended"):
        angles = pd.read_csv(root / "azimuths.csv", index_col="sample")
    evaluate(df, meta, angles, out, "single")
    df.groupby(["method", "view"])[METRICS].mean().to_csv(out / "quality.csv")
    if stage in ("primary", "extended", "pilot"):
        manifest = read(
            resolve_path(cfg["regional_metrics"]["test_labels"]) / "manifest.json"
        )
        flagged = {
            r["sample_id"] for r in manifest["records"] if r.get("failed_searches", 0)
        }
        ok = df[~df["sample"].isin(flagged)]
        ok.groupby(["method", "view"])[["asc_mse", "asc_cos"]].agg(
            ["size", "mean"]
        ).to_csv(out / "quality_converged.csv")
    if len(meta["seeds"]) > 1:
        # This is a costlier ensemble. It is separate from the single-draw main result.
        ens = (
            df.groupby(["method", "view", "sample", "label"])[LOGITS]
            .mean()
            .reset_index()
        )
        ens["seed"] = -1
        ens["correct"] = (ens[LOGITS].to_numpy().argmax(1) == ens.label).astype(int)
        evaluate(ens, meta, angles, out, "ensemble")
    if angles is not None:
        aggregated = df.join(angles, on="sample")
        aggregated["angle_bin"] = np.floor(aggregated.az / 30) * 30
        aggregated.groupby(["view", "method", "angle_bin"]).correct.agg(
            ["size", "mean"]
        ).to_csv(out / "by_azimuth.csv")
    files = (
        [sub / "protocol.json"]
        + sorted(sub.glob("pred_*.csv"))
        + sorted(sub.glob("examples_*.pt"))
        + sorted(out.glob("*.csv"))
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.relative_to(sub)}\n" for p in files),
        encoding="utf8",
    )


if __name__ == "__main__":
    cfg = config()
    summarize(cfg, cfg["comparison"]["stage"])
