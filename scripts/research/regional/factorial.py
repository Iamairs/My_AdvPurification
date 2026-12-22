"""Audit the strength/location, amplitude/support and boost/protection contrasts."""

import numpy as np
import pandas as pd
from adaptive_protocol import read
from adaptive_report import LOGITS, validate
from adaptive_screen import setup
from adaptive_stats import bootstrap
from context_probe import archive
from spatial_fit import fit_dir
from spatial_protect import validate as validate_post
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.factorial import effects, paired_cells


def interval_table(name, frame, meta, cells, angles):
    names, grid = paired_cells(frame, cells, meta["views"], meta["seeds"], meta["ids"])
    deltas = effects(grid)
    matrix = np.concatenate([obs.mean(1) for obs in deltas.values()], 1)
    ci = bootstrap(matrix, angles["class"], np.floor(angles.az / 30))
    rows = []
    for effect, values in deltas.items():
        mean = values.mean(0)
        for j, metric in enumerate(names):
            rows.append(
                [
                    name,
                    effect,
                    metric,
                    len(angles),
                    mean[:, j].mean(),
                    *ci[len(rows)],
                    *mean[:, j],
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "comparison",
            "effect",
            "metric",
            "n",
            "delta",
            "lo_30",
            "hi_30",
            *[f"delta_{s}" for s in meta["seeds"]],
        ],
    )


def anchor_check(a, b, name, ref):
    keys = ["seed", "view", "sample"]
    x = a[a.method == name].set_index(keys).sort_index()
    y = b[b.method == ref].set_index(keys).sort_index()
    if not x.index.equals(y.index):
        raise ValueError("Anchor observation IDs differ")
    np.testing.assert_array_equal(
        x[["label", "pred", *LOGITS]], y[["label", "pred", *LOGITS]]
    )
    np.testing.assert_allclose(
        x[["mse", "asc_cos"]], y[["mse", "asc_cos"]], rtol=1e-5, atol=1e-7
    )


def main():
    cfg = config()
    _, base = setup(cfg)
    _, spatial = fit_dir(cfg)
    source = base / "primary"
    meta = read(source / "protocol.json")
    post = resolve_path(cfg["gain_recovery"]["output"]) / "primary"
    guard = spatial / "protection/primary"
    out = base / "factorial"
    out.mkdir(exist_ok=True)
    if (
        len(meta["ids"]) != 2225
        or meta["seeds"] != [8741, 8742, 8743]
        or meta["views"] != ["clean", "pgd", "autoattack"]
    ):
        raise ValueError("Wrong primary cohort")
    checks = (source / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
    for file in ["protocol.json", *[f"pred_{seed}.csv" for seed in meta["seeds"]]]:
        if f"{file_hash(source / file)}  {file}" not in checks:
            raise ValueError("Different DDIM baseline")
    data = pd.concat(
        [pd.read_csv(source / f"pred_{seed}.csv") for seed in meta["seeds"]],
        ignore_index=True,
    )
    validate(data, meta)
    obs = []
    for directory in [post, guard]:
        protocol = read(directory / "protocol.json")
        if any(
            protocol[k] != meta[k]
            for k in ["classifier", "data", "cache", "ids", "seeds", "views", "batch"]
        ) or protocol["source_protocol"] != file_hash(source / "protocol.json"):
            raise ValueError("Different postprocessing sources")
        df = pd.read_csv(directory / "pred.csv")
        validate_post(df, protocol)
        anchor_check(df, data, "anchor", "floor_uniform")
        obs.append(df)
        archive(directory)
    texture, protection = obs
    anchor_check(
        texture,
        protection,
        "anchor_protected",
        read(guard / "protocol.json")["chosen"]["paired"],
    )
    angles = pd.read_csv(base / "azimuths.csv", index_col="sample").loc[meta["ids"]]
    if not np.array_equal(angles.index.str.split("/").str[1], angles["class"]):
        raise ValueError("Different azimuth classes")
    tables = []
    for name, frame, cells in [
        ("gate_attention", data, ["fixed", "uniform", "fixed_attention", "attention"]),
        ("S_A_gain", texture, ["uniform", "protect", "local", "joint"]),
        (
            "gain_protection",
            texture,
            ["anchor", "uniform", "anchor_protected", "tuned_protected"],
        ),
    ]:
        tables.append(interval_table(name, frame, meta, cells, angles))
    result = pd.concat(tables, ignore_index=True)
    print(result[result.metric == "all"].round(4).to_string(index=False))
    result.to_csv(out / "effects.csv", index=False)
    rows = []
    for frame, a, b in [
        (data, "attention", "uniform"),
        (texture, "anchor_protected", "anchor"),
        (texture, "joint", "uniform"),
    ]:
        for view in meta["views"]:
            x = frame[(frame.view == view) & frame.method.isin([a, b])]
            idx = ["sample", "seed"]
            ok = x.assign(ok=(x.label == x.pred).astype(int)).pivot(
                index=idx, columns="method", values="ok"
            )
            diff = ok[a] - ok[b]
            cos = x.pivot(index=idx, columns="method", values="asc_cos")
            change = cos[a] - cos[b]
            for kind, chosen in [
                ("all", diff.notna()),
                ("rescued", diff == 1),
                ("lost", diff == -1),
                ("unchanged", diff == 0),
            ]:
                d = change[chosen]
                if len(d):
                    rows.append(
                        [
                            a,
                            b,
                            view,
                            kind,
                            len(d),
                            d.index.get_level_values("sample").nunique(),
                            (d > 0).sum(),
                            (d < 0).sum(),
                            d.mean(),
                            d.median(),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns=[
            "method",
            "ref",
            "view",
            "condition",
            "image_seed_pairs",
            "distinct_ids",
            "cos_higher",
            "cos_lower",
            "mean_delta",
            "median_delta",
        ],
    ).to_csv(out / "directions.csv", index=False)
    (out / "sources.csv").write_text(
        "source,sha256\n"
        + "".join(
            f"{p.relative_to(base.parent)},{file_hash(p)}\n"
            for p in [
                source / "summary/SHA256SUMS",
                base / "azimuths.csv",
                post / "SHA256SUMS",
                guard / "SHA256SUMS",
            ]
        ),
        encoding="utf8",
    )
    archive(out)


if __name__ == "__main__":
    main()
