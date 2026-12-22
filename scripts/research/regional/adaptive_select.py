"""Choose one fixed deployment rule exclusively from old validation pairs."""

import csv
import time

import pandas as pd
import torch
from adaptive_protocol import evidence, read
from adaptive_screen import get_prior, setup, stats, validation
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import times


def candidates(cfg, root):
    refined = pd.read_csv(root / "refine_summary.csv")
    f = cfg["refine"]
    expected = (
        len(f["times"])
        * len(f["grids"])
        * len(f["etas"])
        * len(cfg["adaptive"]["models"])
    )
    if len(refined) != expected or not refined.notna().all().all():
        raise ValueError("Incomplete screen")
    chosen = []
    for name in cfg["adaptive"]["models"]:
        item = refined[refined.model == name].iloc[0]
        chosen.append(
            {
                "model": name,
                "grid_name": item.grid,
                "grid": f["grids"][item.grid],
                "eta": float(item.eta),
                "high": int(item.time),
            }
        )
    chosen.append(
        {
            "model": "direct",
            "grid_name": "coarse",
            "grid": f["grids"]["coarse"],
            "eta": 0.0,
            "high": 60,
        }
    )
    return chosen


def noise_stream(seed):
    # Preserve the old 8741 initial field exactly. Auxiliary draws cannot advance it.
    return [
        torch.Generator(device="cuda").manual_seed(k) for k in (seed, seed + 100000)
    ]


def noise(x, streams, grid):
    return [
        torch.randn(x.shape, device=x.device, generator=streams[int(i > 0)])
        for i in range(len(grid) - 1)
    ]


def select(root):
    meta = read(root / "select.json")
    df = pd.read_csv(root / "select.csv")
    n = len(meta["ids"])
    candidates = meta["candidates"]
    keys = ["candidate", "gate", "seed", "sample"]
    df["new"] = df.target == df.label
    df["old"] = df.source == df.label
    if (
        set(df["sample"]) != set(meta["ids"])
        or len(df) != n * len(meta["seeds"]) * len(meta["gates"]) * len(candidates) * 3
        or df.groupby("sample").label.nunique().max() != 1
        or df.duplicated(keys + ["view"]).any()
    ):
        raise ValueError("Invalid selection table")
    wide = df.pivot(index=keys, columns="view", values=["new", "old"])
    if wide.isna().any().any():
        raise ValueError("Unpaired observations")
    metric = pd.DataFrame(index=wide.index)
    for clf in ("new", "old"):
        for view in ("clean", "pgd10", "half"):
            metric[f"{clf}_{view}"] = wide[clf, view]
        for view in ("pgd10", "half"):
            metric[f"{clf}_both_{view}"] = wide[clf, "clean"] & wide[clf, view]
    metric["score"] = metric.filter(like="_both_").mean(axis=1)
    metric["strong"] = metric[["new_pgd10", "old_pgd10"]].mean(axis=1)
    seeding = metric.groupby(keys[:3]).mean()
    seeding.to_csv(root / "select_seeds.csv")
    table = seeding.groupby(keys[:2]).mean().reset_index()
    table["high"] = table.candidate.map(lambda k: candidates[k]["high"])
    table["floor"] = table.candidate.map(lambda k: candidates[k].get("floor", 1))
    table = table.sort_values(
        ["score", "new_clean", "strong", "high"], ascending=[False, False, False, True]
    )
    table.to_csv(root / "select_summary.csv", index=False)
    print(table.round(4).to_string(index=False), flush=True)
    best = table[table.gate != "fixed"].iloc[0]
    lock = dict(
        candidates[int(best.candidate)],
        gate=best.gate,
        model_hashes=meta["model_hashes"],
        validation_score=float(best.score),
        selection_sha256=file_hash(root / "select.csv"),
        classifier=meta["classifier"],
        prior=meta["config"]["adaptive"]["models"][
            candidates[int(best.candidate)]["model"]
        ]["sha256"],
    )
    record(root / "selection.json", lock)
    print("Frozen", lock, flush=True)


@torch.no_grad()
def collect(cfg, choices, names, root, seeds):
    s = cfg["adaptive"]
    root.mkdir(parents=True, exist_ok=True)
    classifiers, views, y, ids, meta = validation(cfg)
    bank, hashes = evidence(cfg)
    views["half"] = torch.lerp(views["clean"], views["pgd10"], 0.5)
    meta.update(
        model_hashes=hashes,
        candidates=choices,
        gates=names,
        seeds=seeds,
    )
    record(root / "select.json", meta)
    start = time.monotonic()
    with (root / "select.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "candidate",
                "gate",
                "seed",
                "sample",
                "view",
                "g",
                "mean_T",
                "label",
                "mse",
                "edit",
                "target",
                "margin",
                "source",
                "source_margin",
            ]
        )
        for j, choice in enumerate(choices):
            pur = get_prior(cfg, choice["model"])
            grid = choice["grid"]
            for seed in meta["seeds"]:
                streams = noise_stream(seed)
                for i in range(0, len(y), s["batch"]):
                    sl = slice(i, i + s["batch"])
                    yy = y[sl].cuda()
                    ref = views["clean"][sl].cuda()
                    draws = noise(ref, streams, grid)
                    for view, v in views.items():
                        x = v[sl].cuda()
                        gates, _ = bank(x)
                        for key in names:
                            g = gates[key]
                            t = times(
                                g,
                                0.0,
                                choice["high"],
                                grid[0],
                                floor=choice.get("floor", 1),
                            )
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z = sample(
                                    pur,
                                    x,
                                    t,
                                    grid,
                                    draws,
                                    choice["eta"],
                                    variance=choice.get("variance", "small"),
                                )
                            rows = stats(z, x, ref, yy, classifiers)
                            for sid, a, b, (
                                label,
                                m,
                                e,
                                new,
                                margin,
                                old,
                                legacy,
                            ) in zip(
                                ids[sl],
                                g.flatten().tolist(),
                                t.flatten().tolist(),
                                rows,
                            ):
                                writer.writerow(
                                    [
                                        j,
                                        key,
                                        seed,
                                        sid,
                                        view,
                                        a,
                                        b,
                                        int(label),
                                        m,
                                        e,
                                        int(new),
                                        margin,
                                        int(old),
                                        legacy,
                                    ]
                                )
                    stream.flush()
                    print(
                        j,
                        seed,
                        min(i + s["batch"], len(y)),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    select(root)


def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    if cfg.get("floor_study", {}).get("enabled", False):
        lock = read(root / "selection.json")
        if file_hash(root / "select.csv") != lock["selection_sha256"]:
            raise ValueError("Different first-stage observations")
        base = {k: lock[k] for k in ("model", "grid_name", "grid", "eta", "high")}
        choices = [
            dict(base, floor=n)
            for n in [1, *cfg["floor_study"]["lows"]]
            if n < lock["high"]
        ]
        collect(
            cfg, choices, [lock["gate"]], root / "floor", cfg["floor_study"]["seeds"]
        )
    else:
        names = ["fixed", "legacy", "local", "texture", "fusion"]
        collect(cfg, candidates(cfg, root), names, root, s["validation_seeds"])


if __name__ == "__main__":
    main()
