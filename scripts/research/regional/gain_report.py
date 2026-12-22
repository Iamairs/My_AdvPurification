"""Validate complete paired tables and report per-image bootstrap intervals."""

import json

import numpy as np
import pandas as pd
from summarize import paired_ci
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def table(root, split):
    meta = json.loads((root / f"{split}.json").read_text(encoding="utf8"))
    df = pd.read_csv(root / f"{split}.csv")
    views = ["clean", "pgd10"] if split == "val" else ["clean", "pgd", "autoattack"]
    ids = set(meta["ids"])
    if not (
        len(ids) == len(meta["ids"])
        and set(df["sample"]) == ids
        and set(df.method) == set(meta["variants"])
        and set(df.seed) == set(meta["seeds"])
        and set(df.view) == set(views)
        and (df.groupby("sample").label.nunique() == 1).all()
        and (df.correct == (df.label == df.pred)).all()
        and np.isfinite(df[["edit", "mse", "mean_T"]]).all().all()
        and (df.mean_T - 180).abs().max() < 0.001
    ):
        raise ValueError("Invalid paired table")
    wide = df.pivot(index=["method", "sample"], columns="view", values="correct")[views]
    if wide.isna().any().any() or len(wide) != len(ids) * len(meta["variants"]):
        raise ValueError("Incomplete paired predictions")
    wide["all"] = wide.min(axis=1)
    counts = wide.groupby("method").sum()
    counts["n"] = len(ids)
    print(counts)
    counts.to_csv(root / f"{split}_counts.csv")
    df.groupby(["method", "view"])[["edit", "mse"]].mean().to_csv(
        root / f"{split}_distortion.csv"
    )
    gates = df[df.method == "gated_attention"]
    if not gates.gate.between(0, 1).all():
        raise ValueError("Invalid global gate")
    stats = gates.groupby("view").gate.agg(
        ["mean", "median", "std", lambda a: (a >= 0.5).mean()]
    )
    stats.columns = ["mean", "median", "std", "fraction_ge_half"]
    stats.to_csv(root / f"{split}_gate.csv")
    print(stats)
    gain = "gain"
    if split == "val":
        selected = json.loads((root / "test.json").read_text(encoding="utf8"))["beta"]
        gain = f"gain_{selected}"
    comparisons = [(gain, ref) for ref in ["uniform", "attention", "benefit"]]
    if split == "test":
        comparisons.extend(
            [(gain, "gain_shift"), (gain, "joint"), ("benefit", "uniform")]
        )
    comparisons.extend(
        [("gated_attention", ref) for ref in ["uniform", "attention", gain]]
    )
    rows = []
    for method, ref in comparisons:
        delta = wide.loc[method] - wide.loc[ref]
        for view, d in delta.items():
            low, high = paired_ci(d)
            rows.append(
                [
                    method,
                    ref,
                    view,
                    len(d),
                    int((d > 0).sum()),
                    int((d < 0).sum()),
                    int(d.sum()),
                    100 * d.mean(),
                    low,
                    high,
                ]
            )
    results = pd.DataFrame(
        rows,
        columns=[
            "method",
            "reference",
            "view",
            "n",
            "wins",
            "losses",
            "net",
            "delta_pp",
            "low",
            "high",
        ],
    )
    results.to_csv(root / f"{split}_paired.csv", index=False)
    print(results[results.view.isin(["all", "clean"])].round(3).to_string(index=False))
    if split == "test":
        per_class = wide.groupby(
            [
                wide.index.get_level_values("method"),
                wide.index.get_level_values("sample")
                .str.split("/")
                .str[1]
                .rename("class"),
            ]
        )
        grouped = per_class.sum()
        grouped["n"] = per_class.size()
        grouped.to_csv(root / "test_classes.csv")


def main():
    root = resolve_path(config()["gain"]["output"])
    for split in ("val", "test"):
        table(root, split)
    files = [
        p
        for p in sorted(root.iterdir())
        if p.suffix in {".pt", ".json", ".csv", ".png"}
    ]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
