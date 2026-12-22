"""Old validation only: compare VP Euler time meshes with nested Brownian increments."""

import csv
import itertools
import time

import numpy as np
import pandas as pd
import torch
from adaptive_protocol import read
from adaptive_refine import indices
from adaptive_screen import get_prior, stats, validation
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise_stream
from adaptive_variance import power
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.progress import resume_tasks
from advpur.research.regional.reverse_vp import draws, reverse, schedule


def setup(cfg):
    s = cfg["vp_study"]
    path = resolve_path(s["output"])
    path.mkdir(exist_ok=True, parents=True)
    return s, path


def mesh_set(s):
    return [
        {"grid": name, "time": t, "mesh": schedule(t, name)}
        for name, t in itertools.product(s["grids"], s["times"])
    ]


def summarize(meta, path):
    df = pd.concat(
        [pd.read_csv(path / f"pred_{m}.csv") for m in meta["models"]], ignore_index=True
    )
    keys = ["model", "grid", "time", "view", "sample"]
    expected = pd.MultiIndex.from_product(
        [meta[k] for k in ("models", "grids", "times", "views", "ids")], names=keys
    )
    if (
        len(df) != len(expected)
        or len(expected.difference(df.set_index(keys).index))
        or df.duplicated(keys).any()
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or df.groupby("sample").label.nunique().max() != 1
    ):
        raise ValueError("Incomplete VP grid")
    for item in meta["meshes"]:
        obs = df[(df.grid == item["grid"]) & (df.time == item["time"])]
        if (obs.calls != len(item["mesh"]) - 1).any():
            raise ValueError("Mismatched model-call counts")
    df["old"] = df.source == df.label
    df["new"] = df.target == df.label
    df["high_ratio"] = df.high / df.high_ref
    table = (
        df.groupby(["model", "grid", "time", "calls", "view"])[
            [
                "old",
                "new",
                "mse",
                "edit",
                "high_ratio",
                "outside",
                "source_margin",
                "margin",
            ]
        ]
        .mean()
        .unstack("view")
    )
    table.columns = ["_".join(k) for k in table.columns]
    table = table.reset_index()
    table["score"] = (table.old_pgd10 + table.new_pgd10) / 2
    table = table.sort_values(
        ["score", "new_clean", "old_clean", "calls"],
        ascending=[False, False, False, True],
    )
    table.to_csv(path / "summary.csv", index=False)
    for k in ["model", "grid"]:
        print(
            table.groupby(k)
            .head(2)[
                [
                    "model",
                    "grid",
                    "time",
                    "calls",
                    "score",
                    "old_clean",
                    "old_pgd10",
                    "new_clean",
                    "new_pgd10",
                    "high_ratio_pgd10",
                ]
            ]
            .round(4)
            .to_string(index=False),
            flush=True,
        )
    files = sorted(path.glob("*.csv")) + [path / "protocol.json"]
    (path / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root = setup(cfg)
    smoke = s.get("smoke", False)
    path = root / ("smoke" if smoke else "grid")
    path.mkdir(exist_ok=True)
    a, base = adaptive_setup(cfg)
    models, views, y, ids, meta = validation(cfg)
    use = indices(y, s["per_class"], s["grid_seed"])
    if [ids[i] for i in use] != read(base / "refine.json")["ids"]:
        raise ValueError("Changed stratified cohort")
    if smoke:
        use = use[:3]
    ids = [ids[i] for i in use]
    views = {k: v[use] for k, v in views.items()}
    y = y[use]
    batch = a["batch"]
    names = s["models"][:1] if smoke else s["models"]
    tasks = mesh_set(s)
    if smoke:
        tasks = [item for item in tasks if item["time"] == 60]
    meta.update(
        ids=ids,
        batch=batch,
        models=names,
        views=list(views),
        meshes=tasks,
        grids=s["grids"],
        seed=s["grid_seed"],
        times=[60] if smoke else s["times"],
        max_time=s["max_time"],
        scope="smoke" if smoke else "120 old validation pairs, fixed noise screening",
        torch=str(torch.__version__),
        amp="bfloat16 denoiser only",
        clip=True,
    )
    if (path / "protocol.json").exists() and read(path / "protocol.json") != meta:
        raise ValueError("Existing VP protocol differs")
    record(path / "protocol.json", meta)
    started = time.monotonic()
    for name in names:
        final = path / f"pred_{name}.csv"
        if final.exists():
            print("already done", name, flush=True)
            continue
        pur = get_prior(cfg, name)
        streams = noise_stream(s["grid_seed"])
        partial = final.with_suffix(".pending")
        count = resume_tasks(partial, name, tasks, ids, y, views, batch)
        print("Verified completed mesh pairs", name, count, flush=True)
        with partial.open("a" if count else "w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            if not count:
                writer.writerow(
                    [
                        "sample",
                        "view",
                        "model",
                        "grid",
                        "time",
                        "calls",
                        "high",
                        "high_ref",
                        "outside",
                        "label",
                        "mse",
                        "edit",
                        "target",
                        "margin",
                        "source",
                        "source_margin",
                    ]
                )
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                yy = y[sl].cuda()
                ref = views["clean"][sl].cuda()
                path_noise = draws(ref, s["max_time"], *streams)
                href = power(ref).tolist()
                for task in tasks:
                    if count:
                        count -= 1
                        continue
                    grid = task["mesh"]
                    for view, tensor in views.items():
                        x = tensor[sl].cuda()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            unclipped = reverse(pur, x, grid, path_noise, clip=False)
                        outside = (
                            ((unclipped < 0) | (unclipped > 1)).float().mean((1, 2, 3))
                        )
                        z = unclipped.clamp(0, 1)
                        results = stats(z, x, ref, yy, models)
                        for sid, h0, h, p, (
                            label,
                            mse,
                            edit,
                            new,
                            margin,
                            old,
                            legacy,
                        ) in zip(
                            ids[sl],
                            href,
                            power(z).tolist(),
                            outside.tolist(),
                            results,
                            strict=True,
                        ):
                            writer.writerow(
                                [
                                    sid,
                                    view,
                                    name,
                                    task["grid"],
                                    task["time"],
                                    len(grid) - 1,
                                    h,
                                    h0,
                                    p,
                                    int(label),
                                    mse,
                                    edit,
                                    int(new),
                                    margin,
                                    int(old),
                                    legacy,
                                ]
                            )
                    f.flush()
                    print(
                        name,
                        i,
                        task["grid"],
                        task["time"],
                        len(grid) - 1,
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
        partial.replace(final)
    summarize(meta, path)


if __name__ == "__main__":
    main()
