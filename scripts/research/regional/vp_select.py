"""Recheck the four frozen VP time choices on all old-source validation pairs."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_protocol import read, references
from adaptive_screen import get_prior, validation
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise_stream
from study import record
from train import config
from train_texture import load_texture
from vp_grid import setup

from advpur.common.artifacts import file_hash
from advpur.research.regional.policies import times
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.reverse_vp import draws, reverse, schedule


def check_files(root, names):
    lines = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for name in names:
        if f"{file_hash(root / name)}  {name}" not in lines:
            raise ValueError(f"Changed source file {name}")


def specification(cfg, model, grid, high, tag):
    mesh = schedule(high + 60, grid)
    return {
        "model": model,
        "prior": cfg["adaptive"]["models"][model]["sha256"],
        "grid": grid,
        "mesh": mesh,
        "high": high,
        "floor": 1,
        "delta": min(60, high - 1),
        "calls": len(mesh) - 1,
        "candidate": tag,
    }


def candidates(cfg, directory, smoke):
    if smoke:
        return [specification(cfg, "bridge", "coarse", 60, "smoke")]
    check_files(directory, ["summary.csv", "protocol.json"])
    source = read(directory / "protocol.json")
    screen = pd.read_csv(directory / "summary.csv")
    settings = cfg["vp_study"]
    if (
        len(source["ids"]) != 120
        or source["seed"] != settings["grid_seed"]
        or any(source[k] != settings[k] for k in ("models", "times", "grids"))
        or source["config"]["adaptive"]["models"] != cfg["adaptive"]["models"]
        or len(screen)
        != len(settings["models"]) * len(settings["grids"]) * len(settings["times"])
        or screen.duplicated(["model", "grid", "time"]).any()
        or not np.isfinite(screen.select_dtypes("number")).all().all()
    ):
        raise ValueError("Mismatched VP grid")
    # The grid report is in priority order, including the original tie-breakers.
    result = []
    for mode in settings["grids"]:
        item = screen[screen.grid == mode].iloc[0]
        result.append(specification(cfg, item.model, mode, int(item.time), mode))
    if not any(
        item["model"] == "bridge" and item["grid"] == "unit" and item["high"] == 120
        for item in result
    ):
        result.append(specification(cfg, "bridge", "unit", 120, "reference"))
    return result


def select(root, meta):
    files = [root / f"pred_{item['candidate']}.csv" for item in meta["candidates"]]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["candidate", "method", "sample", "seed", "view"]
    full = pd.MultiIndex.from_product(
        [
            [item["candidate"] for item in meta["candidates"]],
            meta["methods"],
            meta["ids"],
            meta["seeds"],
            meta["views"],
        ],
        names=keys,
    )
    if (
        df.duplicated(keys).any()
        or len(df) != len(full)
        or len(full.difference(df.set_index(keys).index))
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or df.groupby("sample").label.nunique().max() != 1
        or not df.gate.between(0, 1).all()
        or (df[df.method == "fixed"].gate != 1).any()
        or df[df.method == "uniform"].groupby(["sample", "view"]).gate.std(ddof=0).max()
        > 1e-6
    ):
        raise ValueError("Missing or inconsistent validation observations")
    rows = []
    for s in meta["candidates"]:
        for method in meta["methods"]:
            obs = df[(df.candidate == s["candidate"]) & (df.method == method)].copy()
            budget = 1 + obs.gate * (s["high"] - 1)
            if (obs.mean_T - budget).abs().max() > 1e-3 or obs.std_T.max() > 1e-3:
                raise ValueError("Unequal mean time")
            row = {
                k: v
                for k, v in s.items()
                if k not in ("mesh", "prior", "floor", "delta")
            }
            row.update(method=method, n=len(meta["ids"]), seeds=len(meta["seeds"]))
            for model in ("source", "target"):
                obs["ok"] = (obs[model] == obs.label).astype(int)
                table = obs.pivot(index=["sample", "seed"], columns="view", values="ok")
                row[model + "_clean"] = table.clean.mean()
                row[model + "_pgd10"] = table.pgd10.mean()
                row[model + "_pair"] = table.min(axis=1).mean()
            row["score"] = (row["source_pair"] + row["target_pair"]) / 2
            row["attacked"] = (row["source_pgd10"] + row["target_pgd10"]) / 2
            for view in meta["views"]:
                values = obs[obs.view == view]
                for k in ("asc_cos", "asc_mse", "mse", "mean_T", "edit"):
                    row[view + "_" + k] = values[k].mean()
            rows.append(row)
    result = pd.DataFrame(rows).sort_values(
        ["score", "attacked", "target_clean", "calls"],
        ascending=[False, False, False, True],
    )
    result.to_csv(root / "summary.csv", index=False)
    print(
        result[
            [
                "candidate",
                "model",
                "high",
                "calls",
                "method",
                "target_clean",
                "source_clean",
                "target_pgd10",
                "source_pgd10",
                "score",
                "pgd10_asc_cos",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    if not meta["smoke"]:
        rank = result[result.method == "uniform"]
        fast = rank[rank.candidate.isin(["coarse", "tail", "mid"])].iloc[0].candidate
        lookup = {s["candidate"]: s for s in meta["candidates"]}
        record(
            root / "selection.json",
            {
                "short": lookup[fast],
                "unit": lookup["unit"],
                "texture": meta["texture"],
                "classifier": meta["classifier"],
                "source": meta["source"],
                "max_time": meta["max_time"],
                "validation_sha256": file_hash(root / "summary.csv"),
                "protocol_sha256": file_hash(root / "protocol.json"),
            },
        )
    files += sorted(root.glob("*.json")) + [root / "summary.csv"]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(f)}  {f.name}\n" for f in files), encoding="utf8"
    )


def resources(cfg):
    a, base = adaptive_setup(cfg)
    lock = read(base / "selection.json")
    texture, digest = load_texture(cfg, cfg["texture"]["seeds"][0])
    if digest != lock["model_hashes"]["texture"] or a["batch"] != 48:
        raise ValueError("Different texture model or batch size")
    return texture, digest


@torch.no_grad()
def main():
    cfg = config()
    t, root = setup(cfg)
    a, _ = adaptive_setup(cfg)
    smoke = t.get("smoke", False)
    directory = root / ("select_smoke" if smoke else "select")
    directory.mkdir(exist_ok=True)
    tasks = candidates(cfg, root / "grid", smoke)
    classifiers, views, y, ids, meta = validation(cfg)
    texture, digest = resources(cfg)
    if not smoke:
        prior = read(root / "grid/protocol.json")
        if any(
            prior[k] != meta[k] for k in ("classifier", "source", "data")
        ) or not set(prior["ids"]).issubset(ids):
            raise ValueError("Different validation resources")
    if smoke:
        views = {k: v[:3] for k, v in views.items()}
        y, ids = y[:3], ids[:3]
    heat, refhash = references(cfg, "val", ids)
    batch = a["batch"]
    meta.update(
        ids=list(ids),
        views=list(views),
        methods=["fixed", "uniform"],
        candidates=tasks,
        batch=batch,
        smoke=smoke,
        seeds=t["seeds"]["validation"],
        texture=digest,
        labels_sha256=refhash,
        max_time=t["max_time"] + 60,
        source_grid=None if smoke else file_hash(root / "grid/summary.csv"),
        amp="BF16 denoiser, FP32 states and classifiers",
        scope="old validation only",
    )
    path = directory / "protocol.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Already used for different settings")
    record(path, meta)
    start = time.monotonic()
    for spec in tasks:
        tag = spec["candidate"]
        final = directory / f"pred_{tag}.csv"
        if final.exists():
            print("Existing candidate", tag, flush=True)
            continue
        prior = get_prior(cfg, spec["model"])
        tmp = final.with_suffix(".pending")
        progress = PairedProgress(tmp, file_hash(path))
        # Count batches, including the final short batch for each independent seed.
        steps = len(range(0, len(ids), batch))
        progress.validate({}, steps * len(meta["seeds"]), 1)
        with tmp.open(
            "a" if progress.completed else "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.writer(f)
            if not progress.completed:
                writer.writerow(
                    [
                        "candidate",
                        "method",
                        "sample",
                        "seed",
                        "view",
                        "label",
                        "target",
                        "source",
                        "mean_T",
                        "std_T",
                        "gate",
                        "mse",
                        "edit",
                        "asc_cos",
                        "asc_mse",
                    ]
                )
            for j, seed in enumerate(meta["seeds"]):
                streams = noise_stream(seed)
                for i in range(0, len(ids), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    randomness = draws(ref, meta["max_time"], *streams)
                    index = j * steps + i // batch
                    if index < progress.completed:
                        continue
                    weights = heat[sl].cuda()
                    label = y[sl].cuda()
                    for view, v in views.items():
                        x = v[sl].cuda()
                        gate = texture(x)[0].sigmoid()
                        for method in meta["methods"]:
                            g = gate if method == "uniform" else torch.ones_like(gate)
                            release = times(
                                g, torch.zeros_like(x), spec["high"], spec["mesh"][0]
                            )
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z = reverse(
                                    prior, x, spec["mesh"], randomness, times=release
                                )
                            vals = measures(z, x, ref, weights, release, g)
                            preds = [
                                classifiers[name](z).argmax(1)
                                for name in ("target", "source")
                            ]
                            obs = torch.stack([label, *preds, *vals.values()], 1)
                            if not obs.isfinite().all():
                                raise ValueError("Nonfinite VP output")
                            for sid, row in zip(ids[sl], obs.tolist(), strict=True):
                                writer.writerow(
                                    [
                                        tag,
                                        method,
                                        sid,
                                        seed,
                                        view,
                                        *map(int, row[:3]),
                                        *row[3:],
                                    ]
                                )
                    progress.mark(f, {}, index, index + 1)
                    print(
                        tag,
                        seed,
                        min(i + batch, len(ids)),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        tmp.replace(final)
        progress.file.unlink(missing_ok=True)
    select(directory, meta)


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
