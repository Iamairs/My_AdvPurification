"""Paired rank and margin audits of local evidence, without choosing on test data."""

import numpy as np
import pandas as pd
import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from adaptive_stats import bootstrap
from benefit_collect import load_parts, setup
from benefit_fit import VARIANTS, load_benefit, parameters
from context_probe import archive
from drift_audit import centered, corr, overlap
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.benefit import estimate


def metrics(obs, model, template, which):
    value = obs[which]
    idx = 0 if which == "sensitivity" else 1
    actual = centered(value)
    s, a = obs["stable"], obs["change"]
    # Channel six is the pooled four-stage attention, one is the Gaussian center.
    att = torch.nn.functional.avg_pool2d(obs["attention"], 2)
    center = s[:, 1:2]
    baseline = template[:, idx : idx + 1].expand_as(value)
    axis = torch.stack([centered(t) for t in [att, center, baseline]], 2)
    inv = torch.linalg.pinv(axis)

    def remove(m):
        v = m.unsqueeze(-1)
        return (v - axis @ (inv @ v)).squeeze(-1)

    maps = {"attention": att, "center": center, "template": baseline}
    for name in VARIANTS:
        both = estimate(s, a, name, getattr(model, name))
        maps[name] = both[:, idx : idx + 1]
    if which == "benefit":
        maps["sensitivity_prediction"] = estimate(s, a, "joint", model.joint)[:, :1]
    result = {}
    for method, field in maps.items():
        u = centered(field)
        result[method] = {
            "corr": corr(u, actual),
            "partial": corr(remove(u), remove(actual)),
            "top25": overlap(u, actual),
            "absolute_corr": corr(u, centered(value.abs())),
        }
    return result


def measure(obs, meta, model, template):
    identity = pd.DataFrame(
        {
            "sample": meta["ids"],
            "view": meta["view"],
            "classifier": meta["name"],
            "changed": obs["changed"].numpy(),
            "raw_correct": (obs["raw"] == obs["truth"]).numpy(),
            "first_last": corr(centered(obs["first"]), centered(obs["last"])).numpy(),
            "s_b_corr": corr(
                centered(obs["sensitivity"]), centered(obs["benefit"])
            ).numpy(),
        }
    )
    out = []
    for key in ("sensitivity", "benefit", "first", "last"):
        x = obs[key].flatten(1)
        identity[key + "_mean"] = x.mean(1).numpy()
        identity[key + "_std"] = x.std(1, correction=0).numpy()
        identity[key + "_positive"] = (x > 0).float().mean(1).numpy()
    changed = (
        identity.changed & (identity.benefit_std > 0) & (identity.sensitivity_std > 0)
    )
    identity["included"] = changed
    for which in ("sensitivity", "benefit"):
        result = metrics(obs, model, template, which)
        for name, data in result.items():
            vals = identity[["sample", "classifier", "view"]].copy()
            vals["label"] = which
            vals["method"] = name
            for k, v in data.items():
                vals[k] = v.numpy()
            out.append(vals[changed])
    return identity, pd.concat(out, ignore_index=True)


def pairs(table, angles):
    comparisons = [
        ("joint", "structure"),
        ("joint", "attention"),
        ("joint", "template"),
        ("joint", "additive"),
        ("structure", "attention"),
        ("change", "attention"),
    ]
    rows = []
    for (name, view, label), sub in table.groupby(["classifier", "view", "label"]):
        blocks = []
        for a, b in comparisons:
            obs = sub[sub.method == a].set_index("sample").sort_index()
            ref = sub[sub.method == b].set_index("sample").sort_index()
            if not ref.index.equals(obs.index):
                raise ValueError("Mismatched IDs")
            for metric in ["corr", "partial", "top25"]:
                v = obs[metric] - ref[metric]
                blocks.append(v.values)
                rows.append(
                    [
                        name,
                        view,
                        label,
                        a,
                        b,
                        metric,
                        len(obs),
                        v.mean(),
                        np.nan,
                        np.nan,
                    ]
                )
        az = angles.loc[obs.index] if angles is not None else None
        ci = bootstrap(
            np.stack(blocks, 1),
            obs.index.str.split("/").str[1],
            None if az is None else np.floor(az.az / 30),
        )
        for row, (lo, hi) in zip(rows[-len(ci) :], ci, strict=True):
            row[-2:] = [lo, hi]
    return pd.DataFrame(
        rows,
        columns=[
            "classifier",
            "view",
            "label",
            "method",
            "reference",
            "metric",
            "n",
            "delta",
            "lo",
            "hi",
        ],
    )


def main():
    cfg = config()
    s, root = setup(cfg)
    torch.set_num_threads(3)
    _, common = adaptive_setup(cfg)
    stage = s["stage"]
    model, template, lock = load_benefit(cfg)
    train = set(lock["ids"])
    if stage == "val":
        studies = [("old", "pgd10"), ("target", "pgd10")]
    elif stage == "primary":
        studies = [("target", "pgd"), ("target", "autoattack")]
        if read(root / "val/report/protocol.json")["regression"] != lock["weights"]:
            raise ValueError("Different validation model")
    else:
        raise ValueError("No fitting in this stage")
    out = root / stage / "report"
    out.mkdir(exist_ok=True)
    sources = {}
    ids = []
    rows = []
    for name, view in studies:
        folder = root / stage / f"{name}_{view}"
        meta, obs = load_parts(folder)
        if (
            meta["classifier"] != lock["classifier"][name]
            or parameters(meta["settings"]) != lock["settings"]
            or meta["evidence"] != lock["evidence"]
            or meta["stage"] != stage
            or len(meta["ids"]) != (413 if stage == "val" else 2225)
            or train.intersection(meta["ids"])
            or meta["name"] != name
            or meta["view"] != view
        ):
            raise ValueError("Incorrect audit inputs")
        if stage == "primary":
            ref = read(common / "primary/protocol.json")
            if ref["ids"] != meta["ids"] or ref["cache"] != meta["source"]["cache"]:
                raise ValueError("Changed cache or ID list")
        id_tab, metrics_tab = measure(obs, meta, model, template)
        ids.append(id_tab)
        rows.append(metrics_tab)
        sources[folder.name] = file_hash(folder / "hashes.json")
    info = pd.concat(ids, ignore_index=True)
    df = pd.concat(rows, ignore_index=True)
    key = ["classifier", "view"]
    index = [*key, "label", "method"]
    if (
        info.duplicated([*key, "sample"]).any()
        or df.duplicated([*index, "sample"]).any()
        or not np.isfinite(df.select_dtypes("number")).all().all()
    ):
        raise ValueError("Missing or duplicated records")
    info.to_csv(out / "measurements.csv", index=False)
    df.to_csv(out / "observations.csv", index=False)
    info.groupby(key).agg(
        n=("changed", "size"),
        changed=("changed", "sum"),
        included=("included", "sum"),
        raw_correct=("raw_correct", "sum"),
    ).to_csv(out / "support.csv")
    info[info.included].drop(columns="sample").groupby(key).mean().to_csv(
        out / "targets.csv"
    )
    tab = df.groupby(index)[["corr", "partial", "top25", "absolute_corr"]].mean()
    tab.to_csv(out / "summary.csv")
    print(tab.round(4).to_string(), flush=True)
    angles = (
        pd.read_csv(common / "azimuths.csv", index_col="sample")
        if stage == "primary"
        else None
    )
    pairs(df, angles).to_csv(out / "paired.csv", index=False)
    record(
        out / "protocol.json",
        {
            "regression": lock["weights"],
            "sources": sources,
            "cfg": cfg,
            "scope": "post-fit local recovery label analysis",
        },
    )
    archive(out)


if __name__ == "__main__":
    main()
