"""Keep all classification rows. Recheck localization on genuinely changed inputs."""

import pandas as pd
import torch
from adaptive_protocol import read
from drift_fit import setup
from spatial_fit import fit_dir
from study import data, record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def restricted(df, cols, group, ids, flags):
    if set(df["sample"]) != set(ids) or df.duplicated([*group, "sample"]).any():
        raise ValueError("Unexpected localization cohort")
    rows = []
    for key, part in df.groupby(group):
        if set(part["sample"]) != set(ids):
            raise ValueError("Incomplete per-image observations")
        view = key[-1].removeprefix("masked_")
        no_change = part["sample"].isin(flags[view])
        ok = part.loc[~no_change]
        stats = ok[cols].mean()
        rows.append([*key, len(part), int(no_change.sum()), len(ok), *stats.tolist()])
    return pd.DataFrame(rows, columns=[*group, "n", "unchanged", "informative", *cols])


@torch.no_grad()
def main():
    cfg = config()
    _, base = setup(cfg)
    _, spatial = fit_dir(cfg)
    out = base / "support"
    out.mkdir(exist_ok=True)
    old = resolve_path(cfg["regional"]["output"])
    clf, views, y, ids, meta = data(cfg, "test")
    confirm = read(old / "confirm.json")
    if any(meta[k] != confirm[k] for k in ("classifier", "cache", "data")):
        raise ValueError("Changed cohort")
    pred = torch.cat([clf(v.cuda()).argmax(1).cpu() for v in views["clean"].split(48)])
    wrong = {sid for sid, bad in zip(ids, (pred != y).tolist(), strict=True) if bad}
    flags = {
        k: {
            sid
            for sid, b in zip(
                ids, (x == views["clean"]).flatten(1).all(1).tolist(), strict=True
            )
            if b
        }
        for k, x in views.items()
    }
    checks = []
    for label, idx in [("full", ids), ("primary", confirm["ids"])]:
        for name, s in flags.items():
            keys = set(idx)
            checks.append(
                [
                    label,
                    name,
                    len(idx),
                    len(keys & s),
                    len(keys & wrong),
                    len(keys & wrong & s),
                ]
            )
    support = pd.DataFrame(
        checks, columns=["cohort", "view", "total", "unchanged", "wrong_clean", "both"]
    )
    support.to_csv(out / "support.csv", index=False)
    print(support.to_string(index=False), flush=True)
    reports = [
        (
            old / "test_maps.csv",
            "restorer",
            ["a_corr", "a_hit", "delta_rms_corr"],
            ["seed", "view"],
            ids,
        ),
        (
            old / "localized.csv",
            "localized",
            ["auc", "active", "inactive"],
            ["seed", "view"],
            ids,
        ),
        (
            spatial / "maps_primary/contamination.csv",
            "contamination",
            ["corr", "coherent", "overlap", "auc"],
            ["seed", "name", "view"],
            confirm["ids"],
        ),
    ]
    fingerprints = {}
    for path, tag, metrics, group, idx in reports:
        fingerprints[tag] = file_hash(path)
        df = pd.read_csv(path)
        results = restricted(df, metrics, group, idx, flags)
        results.to_csv(out / (tag + ".csv"), index=False)
        table = results.groupby(group[1:]).mean(numeric_only=True).drop(columns="seed")
        table.to_csv(out / (tag + "_mean.csv"))
        print(tag, table.round(5).to_string(), flush=True)
    primary = resolve_path(cfg["adaptive"]["output"]) / "primary"
    parent = read(primary / "protocol.json")
    if parent["ids"] != confirm["ids"] or parent["classifier"] != meta["classifier"]:
        raise ValueError("Changed classification cohort")
    manifest = (primary / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
    subsets = []
    for seed in parent["seeds"]:
        path = primary / f"pred_{seed}.csv"
        digest = file_hash(path)
        if f"{digest}  {path.name}" not in manifest:
            raise ValueError("Unverified predictions")
        fingerprints[path.name] = digest
        obs = pd.read_csv(path)
        keep = obs.loc[obs.view == "clean"]
        clean_ids = set(keep.loc[keep.label == keep.raw_pred, "sample"])
        if clean_ids != set(confirm["ids"]) - wrong:
            raise ValueError("Different raw classifications")
        wide = obs.pivot(index=["method", "sample"], columns="view", values="correct")
        wide["all"] = wide.min(axis=1)
        if wide.isna().any().any() or len(wide) != len(confirm["ids"]) * len(
            parent["methods"]
        ):
            raise ValueError("Missing outcomes")
        for correct in (True, False):
            m = wide.index.get_level_values("sample").isin(clean_ids) == correct
            agg = wide.loc[m].groupby("method").sum()
            agg["seed"] = seed
            agg["original_correct"] = correct
            agg["n"] = (
                len(clean_ids) if correct else len(confirm["ids"]) - len(clean_ids)
            )
            subsets.append(agg.reset_index())
    counts = pd.concat(subsets)
    counts.to_csv(out / "original_correct_counts.csv", index=False)
    scores = counts.copy()
    for k in ["clean", "pgd", "autoattack", "all"]:
        scores[k] = 100 * scores[k] / scores.n
    scores.groupby(["method", "original_correct"])[
        ["n", "clean", "pgd", "autoattack", "all"]
    ].mean().to_csv(out / "original_correct_mean.csv")
    meta.update(
        unchanged={k: sorted(v) for k, v in flags.items()},
        source=fingerprints,
        scope="localization only",
    )
    record(out / "protocol.json", meta)
    files = sorted(out.glob("*.csv")) + [out / "protocol.json"]
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
