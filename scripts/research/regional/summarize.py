"""Validate denominators, aggregate by image and bootstrap paired changes."""

import json

import numpy as np
import pandas as pd
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def paired_ci(delta):
    # Keep all seeds together. Resample image IDs within class.
    rng = np.random.default_rng(623)
    total = np.zeros(5000)
    for _, values in delta.groupby(delta.index.str.split("/").str[1]):
        total += rng.choice(values.to_numpy(), size=(5000, len(values))).sum(1)
    return np.percentile(total / len(delta) * 100, [2.5, 97.5])


def summarize(root, tag):
    meta = json.loads((root / f"{tag}.json").read_text(encoding="utf8"))
    df = pd.read_csv(root / f"{tag}.csv")
    ids = set(meta["ids"])
    views = ["clean", "pgd10"] if tag == "val" else ["clean", "pgd", "autoattack"]
    settings = meta["config"]["regional"]
    # The initial pilot stored its inference seeds in the resolved configuration.
    seeds = meta.get("seeds", settings["ddim_seeds" if tag == "ddim" else "seeds"])
    assert set(df.seed) == set(seeds) and set(df.view) == set(views)
    assert (df.correct == (df.label == df.pred)).all()
    assert np.isfinite(df[["mse", "edit"]]).all().all()
    assert df.groupby("sample").label.nunique().max() == 1
    if "mean_T" in df:
        assert (df.mean_T - 180).abs().max() < 0.001
        assert set(df.method) == set(meta["variants"])
    assert set(df["sample"]) == ids
    idx = ["seed", "sample", "method"]
    wide = df.pivot(index=idx, columns="view", values="correct")
    assert not wide.isna().any().any()
    assert len(wide) == len(ids) * len(seeds) * df.method.nunique()
    wide["all"] = wide.min(axis=1)
    counts = wide.groupby(["seed", "method"]).sum()
    counts["n"] = len(ids)
    counts.to_csv(root / f"{tag}_counts.csv")
    metrics = df.groupby(["method", "view"])[["mse", "edit"]].mean()
    metrics.to_csv(root / f"{tag}_distortion.csv")
    means = wide.groupby(["sample", "method"]).mean()
    table = means.groupby("method").mean() * 100
    table.to_csv(root / f"{tag}_accuracy.csv")
    print(tag, len(ids), table[views + ["all"]].round(3).to_string())
    contrasts = [("joint", b) for b in ("uniform", "A", "attention", "shift")]
    contrasts += [
        (a, "uniform")
        for a in ("attention", "A", "joint_att", "oracle_energy", "joint_equal_rms")
    ]
    rows = []
    for a, b in contrasts:
        if a not in table.index:
            continue
        diff = means.xs(a, level="method") - means.xs(b, level="method")
        for view in diff:
            v = diff[view]
            lo, hi = paired_ci(v)
            rows.append(
                [
                    a,
                    b,
                    view,
                    len(v),
                    v.mean() * 100,
                    lo,
                    hi,
                    (v > 0).sum(),
                    (v < 0).sum(),
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "method",
            "reference",
            "view",
            "n",
            "delta_pp",
            "lo",
            "hi",
            "better",
            "worse",
        ],
    ).to_csv(root / f"{tag}_paired.csv", index=False)
    return ids


def main():
    root = resolve_path(config()["regional"]["output"])
    ids = {tag: summarize(root, tag) for tag in ("val", "test", "ddim", "confirm")}
    assert not ids["ddim"] & ids["confirm"]
    assert ids["ddim"] | ids["confirm"] == ids["test"]
    for tag in ("val", "test"):
        maps = pd.read_csv(root / f"{tag}_maps.csv")
        maps.loc[maps.view == "clean", ["a_corr", "a_hit", "delta_rms_corr"]] = np.nan
        maps.groupby("view").mean(numeric_only=True).drop(columns="seed").to_csv(
            root / f"{tag}_reliability.csv"
        )
    df = pd.read_csv(root / "test.csv")
    rows = []
    for key in ("clutter", "bright", "shadow", "edge", "weak"):
        g = df.groupby(["method", "view"])[[key, key + "_n"]].sum()
        score = (
            (g[key] / g[key + "_n"] * 255**2).dropna().rename("mse_255").reset_index()
        )
        score["region"] = key
        rows.append(score)
    pd.concat(rows).to_csv(root / "regions.csv", index=False)
    loc = pd.read_csv(root / "localized.csv")
    assert (
        set(loc["sample"]) == ids["test"]
        and not loc.duplicated(["sample", "view", "seed"]).any()
    )
    loc.groupby(["seed", "view"]).mean(numeric_only=True).to_csv(
        root / "localized_means.csv"
    )
    files = sorted(p for p in root.iterdir() if p.suffix in {".csv", ".json", ".pt"})
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
