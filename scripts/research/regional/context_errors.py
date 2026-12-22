"""Analyze observed class-specific recoveries and reproducibility of label changes."""

import numpy as np
import pandas as pd
from adaptive_protocol import read
from adaptive_stats import paired
from context_probe import archive, load, setup
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def old_vp(cfg, primary, meta, labels):
    folder = resolve_path(
        cfg.get("historical_vp", "outputs/diffpure/research_bridge_vpsde_20261207")
    )
    lock = read(primary.parent / "history/provenance.json")
    pipe = read(folder / "pipeline.json")
    if (
        lock["primary"] != file_hash(primary / "protocol.json")
        or lock["pipeline"] != file_hash(folder / "pipeline.json")
        or lock["rows"]["bridge"]["weights"] != meta["lock"]["prior"]
    ):
        raise ValueError("Different history or bridge")
    run = resolve_path(pipe["results"]["bridge"]["run"])
    file = run / "metrics/per_sample.csv"
    if file_hash(file) != lock["rows"]["bridge"]["table"]:
        raise ValueError("Historical record changed")
    tab = pd.read_csv(file).set_index("sample_id").loc[meta["ids"]]
    if not np.array_equal(tab.label, labels):
        raise ValueError("Different historical labels")
    keys = ["clean", *[s["name"] for s in pipe["protocol"]["attacks"]]]
    views = []
    for v, k in zip(meta["views"], keys, strict=True):
        obs = pd.DataFrame(
            {
                "sample": tab.index,
                "pred": tab[k + "_prediction"].values,
                "view": v,
                "label": tab.label.values,
                "method": "vp120",
                "seed": lock["seed"],
            }
        )
        views.append(obs)
    return pd.concat(views, ignore_index=True), lock


def read_tables(cfg, primary, meta, pop):
    sums = (primary / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
    df = []
    for seed in meta["seeds"]:
        file = primary / f"pred_{seed}.csv"
        if f"{file_hash(file)}  {file.name}" not in sums:
            raise ValueError("Changed primary")
        data = pd.read_csv(file)
        df.append(data[data.method.isin(["uniform", "attention", "shift", "joint"])])
    data = pd.concat(df, ignore_index=True)
    old, lock = old_vp(cfg, primary, meta, pop.label)
    raw = data.groupby(["sample", "view"]).raw_pred
    if raw.nunique().max() != 1:
        raise ValueError("Different unpurified predictions")
    cols = ["sample", "seed", "view", "method", "label", "pred"]
    obs = (
        pd.concat([data[cols], old], ignore_index=True)
        .join(raw.first(), on=["sample", "view"])
        .join(pop.set_index("sample")[["class", "size"]], on="sample")
    )
    if (
        obs.duplicated(cols[:-2]).any()
        or obs.isna().any().any()
        or obs.groupby("sample").label.nunique().max() != 1
    ):
        raise ValueError("Changed data or predictions")
    names = np.asarray(meta["data"]["classes"])
    sizes = pop.groupby("label")["size"].first().to_numpy()
    obs["prediction"] = names[obs.pred]
    obs["raw_name"] = names[obs.raw_pred]
    obs["size_match"] = sizes[obs.pred] == obs["size"]
    obs["right"] = (obs.pred == obs.label).astype(int)
    obs["same_wrong"] = (obs.pred == obs.raw_pred) & (obs.right == 0)
    obs["new_wrong"] = (obs.pred != obs.raw_pred) & (obs.right == 0)
    if (
        obs.loc[obs.view != "clean", "raw_pred"]
        == obs.loc[obs.view != "clean", "label"]
    ).any():
        raise ValueError("An attacked original was correct, update transition protocol")
    return obs, lock


def main():
    cfg = config()
    _, root, primary, meta = setup(cfg)
    path = root / "errors"
    path.mkdir(exist_ok=True)
    _, pop, _ = load(cfg, "test", meta)
    obs, lock = read_tables(cfg, primary, meta, pop)
    keys = ["method", "seed", "sample"]
    wide = obs.pivot(index=keys, columns="view", values="right")[meta["views"]]
    if wide.isna().any().any() or len(wide) != len(pop) * (4 * len(meta["seeds"]) + 1):
        raise ValueError("Incomplete class analysis")
    wide["all"] = wide.min(axis=1)
    joined = wide.join(pop.set_index("sample")[["class", "size"]], on="sample")
    metrics = list(wide.columns)
    info = joined.groupby(["method", "class"])[metrics].mean()
    info["n"] = (
        pop.groupby("class").size().reindex(info.index.get_level_values("class")).values
    )
    info.to_csv(path / "accuracy.csv")
    info.groupby("method")[metrics].mean().to_csv(path / "balanced.csv")
    joined["native"] = joined["size"] == "128x128"
    joined.groupby(["method", "native"])[metrics].mean().to_csv(
        path / "shape_groups.csv"
    )
    crit = ["method", "view", "class"]
    tab = obs.groupby(crit)[["right", "same_wrong", "new_wrong", "size_match"]].mean()
    if not np.allclose(tab[["right", "same_wrong", "new_wrong"]].sum(axis=1), 1):
        raise ValueError("Mismatched partition")
    tab.to_csv(path / "transitions.csv")
    obs.groupby(["method", "view"])[
        ["right", "same_wrong", "new_wrong", "size_match"]
    ].mean().to_csv(path / "changes.csv")
    mat = obs.groupby([*crit, "prediction"]).size()
    mat.rename("n").to_csv(path / "confusion.csv")
    mat.loc[mat.groupby(level=crit).idxmax()].rename("n").to_csv(path / "majority.csv")
    rec = []
    for (method, view), group in obs[obs.method != "vp120"].groupby(["method", "view"]):
        a = group.pivot(index="sample", columns="seed", values="pred").loc[meta["ids"]]
        y = pop.label.to_numpy()
        raw = (
            group.drop_duplicates("sample")
            .set_index("sample")
            .loc[meta["ids"]]
            .raw_pred
        )
        values = a.to_numpy()
        status = values == y[:, None]
        rec.append(
            pd.DataFrame(
                {
                    "method": method,
                    "view": view,
                    "class": pop["class"],
                    "sample": meta["ids"],
                    "all_right": status.all(1),
                    "sometimes": status.any(1) & ~status.all(1),
                    "always_wrong": ~status.any(1),
                    "always_same_wrong": (values == values[:, :1]).all(1)
                    & ~status.any(1),
                    "always_raw_wrong": (values == raw.to_numpy()[:, None]).all(1)
                    & ~status.any(1),
                }
            )
        )
    rep = pd.concat(rec, ignore_index=True)
    cols = list(rep.columns[4:])
    for groupby, name in [(["method", "view"], "stable"), (crit, "stable_classes")]:
        rep.groupby(groupby)[cols].sum().to_csv(path / f"{name}.csv")
    angle = pd.read_csv(primary.parent / "azimuths.csv", index_col="sample")
    effects = []
    for label in ["none", *meta["data"]["classes"]]:
        cohort = wide[
            ~wide.index.get_level_values("sample").isin(
                pop.loc[pop["class"] == label, "sample"]
            )
        ]
        effects.append(
            paired(cohort, [("attention", "uniform")], angle).assign(excluded=label)
        )
    pd.concat(effects, ignore_index=True).to_csv(
        path / "without_class.csv", index=False
    )
    record(
        path / "protocol.json",
        {
            "history": lock,
            "sources": meta["seeds"],
            "cfg": cfg,
            "scope": "post hoc descriptive fixed-cache analysis",
        },
    )
    archive(path)
    print(info["all"].unstack("method").round(4).to_string())


if __name__ == "__main__":
    main()
