"""Validation-only variance diagnostic using the exact earlier 120-chip subset."""

import csv
import time

import pandas as pd
import torch
import torch.nn.functional as F
from adaptive_protocol import read
from adaptive_refine import indices
from adaptive_screen import get_prior, setup, stats, validation
from study import record
from train import config

from advpur.research.regional.adaptive import innovations, sample


def power(x):
    high = x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return high.square().mean((1, 2, 3)).sqrt()


def summarize(root):
    df = pd.read_csv(root / "variance.csv")
    df["old"] = df.source == df.label
    df["new"] = df.target == df.label
    df["high_ratio"] = df.high / df.clean_high
    if df.duplicated(["model", "grid", "mode", "time", "sample", "view"]).any():
        raise ValueError("Duplicated measurements")
    grouped = df.groupby(["mode", "model", "grid", "time", "view"])[
        ["old", "new", "high_ratio", "mse", "edit"]
    ].mean()
    wide = grouped.unstack("view")
    if (
        df.groupby(["model", "grid", "mode", "time", "view"]).size() != 120
    ).any() or wide.isna().any().any():
        raise ValueError("Incomplete diagnostic")
    wide.columns = ["_".join(k) for k in wide.columns]
    wide["score"] = (wide["old_pgd10"] + wide["new_pgd10"]) * 0.5
    wide = wide.sort_values(["score", "new_clean", "old_clean"], ascending=False)
    wide.to_csv(root / "variance_summary.csv")
    print(wide.groupby("mode").head(2).round(3).to_string(), flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    f = cfg["refine"]
    classifiers, views, y, ids, meta = validation(cfg)
    use = indices(y, f["per_class"], f["seed"])
    ids = [ids[i] for i in use]
    if ids != read(root / "refine.json")["ids"]:
        raise ValueError("Changed refinement set")
    meta.update(
        ids=ids,
        seed=f["seed"],
        models=["bridge", "native", "direct"],
        grids=["quadratic", "geometric"],
        modes=["ddim", "small", "learned", "large", "euler"],
        levels={
            "bridge": [90, 120, 150, 180],
            "native": [90, 120, 150, 180],
            "direct": [60, 90, 120],
        },
    )
    record(root / "variance.json", meta)
    views = {k: v[use] for k, v in views.items()}
    y = y[use]
    start = time.monotonic()
    with (root / "variance.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "view",
                "model",
                "grid",
                "mode",
                "time",
                "high",
                "clean_high",
                "label",
                "mse",
                "edit",
                "target",
                "margin",
                "source",
                "source_margin",
            ]
        )
        for name in meta["models"]:
            pur = get_prior(cfg, name)
            rng = torch.Generator(device="cuda").manual_seed(f["seed"])
            for i in range(0, len(y), s["batch"]):
                sl = slice(i, i + s["batch"])
                yy = y[sl].cuda()
                ref = views["clean"][sl].cuda()
                draws = innovations(ref, s["grid"], rng)
                baseline = power(ref).tolist()
                for grid_name in meta["grids"]:
                    grid = f["grids"][grid_name]
                    for view, tensor in views.items():
                        x = tensor[sl].cuda()
                        for mode in meta["modes"]:
                            for t in meta["levels"][name]:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    z = sample(
                                        pur,
                                        x,
                                        x.new_tensor(t),
                                        grid,
                                        draws,
                                        int(mode != "ddim"),
                                        variance=mode if mode != "ddim" else "small",
                                    )
                                rows = stats(z, x, ref, yy, classifiers)
                                for sid, h, h0, (
                                    label,
                                    mse,
                                    edit,
                                    new,
                                    margin,
                                    old,
                                    legacy,
                                ) in zip(ids[sl], power(z).tolist(), baseline, rows):
                                    writer.writerow(
                                        [
                                            sid,
                                            view,
                                            name,
                                            grid_name,
                                            mode,
                                            t,
                                            h,
                                            h0,
                                            int(label),
                                            mse,
                                            edit,
                                            int(new),
                                            margin,
                                            int(old),
                                            legacy,
                                        ]
                                    )
                    stream.flush()
                    print(
                        name,
                        i,
                        grid_name,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    summarize(root)


if __name__ == "__main__":
    main()
