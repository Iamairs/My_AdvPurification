"""Compare localized and full observations without mixing their denominators."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_refine import indices
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stats import paired
from cross_compare import policy
from spatial_metrics import smooth_mask
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.adaptive import sample
from advpur.research.regional.heterogeneous import allocations
from advpur.research.regional.policies import times
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.routing import attention


def observations(cfg):
    r = cfg["regional_trial"]
    stage = r["stage"]
    if stage not in ("diagnostic", "validation", "primary"):
        raise ValueError("Unknown comparison")
    validation = stage != "primary"
    clf, views, y, ids, meta = inputs(cfg, "validation" if validation else "primary")
    old = None
    if validation:
        old, info = load_classifier(
            cfg["adaptive"]["source_classifier"],
            "cuda",
            expected_classes=meta["data"]["classes"],
        )
        if info["sha256"] != meta["source"]:
            raise ValueError("Wrong old classifier")
        views.pop("half")
    mask = smooth_mask(len(ids), r["mask_seed"])
    for key in list(views)[1:]:
        views[f"masked_{key}"] = torch.lerp(views["clean"], views[key], mask)
    if stage == "diagnostic":
        use = indices(y, r["count"] // 10, cfg["refine"]["seed"])
        views = {k: v[use] for k, v in views.items()}
        ids = [ids[j] for j in use]
        _, base = adaptive_setup(cfg)
        if ids != read(base / "refine.json")["ids"]:
            raise ValueError("Diagnostic cohort changed")
        y, mask = y[use], mask[use]
    heat, refhash = references(cfg, meta["split"], ids)
    meta.update(
        ids=list(ids),
        stage=stage,
        views=list(views),
        label_sha256=refhash,
        methods=r["validation_modes" if validation else "test_modes"],
        seeds=[r["diagnostic_seed"]]
        if stage == "diagnostic"
        else r["validation_seeds" if validation else "test_seeds"],
        batch=cfg["adaptive"]["batch"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        scope="fixed classifier transfer and synthetic local diagnostic",
    )
    return clf, old, views, y, ids, mask, heat, meta


def regional_means(z, ref, t, mask):
    result = []
    for weight in (mask, 1 - mask):
        norm = weight.sum((1, 2, 3)).clamp_min(1e-10)
        result.extend(
            [(v * weight).sum((1, 2, 3)) / norm for v in ((z - ref).square(), t)]
        )
    return result


def split_report(df, meta, root, angles, model):
    cmp = [
        ("combined", "even"),
        ("combined", "shifted"),
        ("combined", "local"),
        ("combined", "shifted_scatter"),
        ("local", "even"),
        ("scatter", "even"),
        ("conditioned", "attn"),
        ("conditioned", "even"),
        ("attn", "even"),
    ]
    frame = df.assign(ok=(df[model] == df.label).astype(int))
    wide = frame.pivot(index=["method", "seed", "sample"], columns="view", values="ok")
    for view in ("full", "local"):
        cols = ["clean"] + [
            k
            for k in meta["views"]
            if k != "clean" and k.startswith("masked_") == (view == "local")
        ]
        part = wide[cols].copy()
        part["all"] = part.min(axis=1)
        part.groupby(["method", "seed"]).sum().to_csv(
            root / f"{model}_{view}_counts.csv"
        )
        stats = part.groupby("method").mean() * 100
        stats.to_csv(root / f"{model}_{view}_accuracy.csv")
        print(model, view, stats.round(2).to_string(), flush=True)
        paired(part, cmp, angles).to_csv(
            root / f"{model}_{view}_paired.csv", index=False
        )


def report(meta, root, base):
    df = pd.concat(
        [pd.read_csv(root / f"pred_{seed}.csv") for seed in meta["seeds"]],
        ignore_index=True,
    )
    keys = ["method", "seed", "sample", "view"]
    target = pd.MultiIndex.from_product(
        [meta[k] for k in ("methods", "seeds", "ids", "views")], names=keys
    )
    if (
        df.duplicated(keys).any()
        or len(target) != len(df)
        or len(target.difference(df.set_index(keys).index))
        or df.groupby("sample").label.nunique().max() != 1
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or not df.asc_cos.between(-1.0001, 1.0001).all()
    ):
        raise ValueError("Invalid observations")
    if (df.mean_T - (90 + 60 * df.gate)).abs().max() > 0.001:
        raise ValueError("Different time budgets")
    spread = df.pivot(index=keys[1:], columns="method", values="std_T")
    if (spread.combined - spread.shifted).abs().max() > 1e-4:
        raise ValueError("Shift is not a histogram control")
    angles = None
    if meta["stage"] == "primary":
        angles = pd.read_csv(base / "azimuths.csv", index_col="sample")
    for model in ["pred", "old_pred"] if meta["split"] == "val" else ["pred"]:
        split_report(df, meta, root, angles, model)
    cols = [
        "mean_T",
        "std_T",
        "gate",
        "mixed",
        "mse",
        "edit",
        "asc_cos",
        "asc_mse",
        "mse_in",
        "time_in",
        "mse_out",
        "time_out",
    ]
    df.groupby(["view", "method"])[cols].mean().to_csv(root / "quality.csv")
    df = df.drop_duplicates(["sample", "view"])
    df.assign(correct=df.raw_pred == df.label).groupby("view").correct.agg(
        ["sum", "mean", "size"]
    ).to_csv(root / "raw.csv")
    files = sorted(root.glob("*.csv")) + [root / "protocol.json"]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


@torch.no_grad()
def run(cfg):
    r = cfg["regional_trial"]
    stage = r["stage"]
    _, base = adaptive_setup(cfg)
    out = resolve_path(r["output"]) / stage
    out.mkdir(exist_ok=True, parents=True)
    clf, old, views, y, ids, mask, heat, meta = observations(cfg)
    model, net, spec = policy(cfg)
    lock = spec["lock"]
    grid = lock["grid"]
    if (
        meta["classifier"] != lock["classifier"]
        or r["level"] != lock["floor"]
        or r["level"] != 90
        or r["step"] != model.delta
        or lock["high"] != 150
    ):
        raise ValueError("Changed deployment policy")
    meta.update(spec=spec, nfe=len(grid) - 1, autocast="DDIM bfloat16")
    if stage != "diagnostic":
        meta["settings"] = r
    path = out / "protocol.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Changed protocol at output")
    record(path, meta)
    batch = meta["batch"]
    start = time.monotonic()
    for seed in meta["seeds"]:
        final = out / f"pred_{seed}.csv"
        if final.is_file():
            continue
        temp = final.with_suffix(".pending")
        streams = noise_stream(seed)
        progress = PairedProgress(temp, file_hash(path))
        progress.validate({}, len(ids), batch)
        with temp.open(
            "a" if progress.completed else "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.writer(f)
            if not progress.completed:
                writer.writerow(
                    [
                        "seed",
                        "sample",
                        "view",
                        "method",
                        "label",
                        "pred",
                        "old_pred",
                        "raw_pred",
                        "mean_T",
                        "std_T",
                        "gate",
                        "mse",
                        "edit",
                        "asc_cos",
                        "asc_mse",
                        "mixed",
                        "mse_in",
                        "time_in",
                        "mse_out",
                        "time_out",
                    ]
                )
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                ref, h, m, yy = (
                    views["clean"][sl].cuda(),
                    heat[sl].cuda(),
                    mask[sl].cuda(),
                    y[sl].cuda(),
                )
                draws = noise(ref, streams, grid)
                if i < progress.completed:
                    continue
                for view, tensor in views.items():
                    x = tensor[sl].cuda()
                    g = model.evidence(x)[0][lock["gate"]]
                    fields, extra = allocations(attention(clf, x), net(x), r["safety"])
                    raw = clf(x).argmax(1)
                    for method in meta["methods"]:
                        t = times(
                            g,
                            fields[method],
                            lock["high"],
                            grid[0],
                            r["step"],
                            floor=r["level"],
                        )
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            z = sample(model.prior, x, t, grid, draws, lock["eta"])
                        logits = clf(z)
                        pred = logits.argmax(1)
                        legacy = old(z).argmax(1) if old else torch.full_like(yy, -1)
                        metrics = measures(z, x, ref, h, t, g)
                        rows = torch.stack(
                            [
                                yy,
                                pred,
                                legacy,
                                raw,
                                *metrics.values(),
                                extra["mixed"].flatten(),
                                *regional_means(z, ref, t, m),
                            ],
                            1,
                        )
                        if not rows.isfinite().all() or not logits.isfinite().all():
                            raise ValueError("Nonfinite row")
                        for sid, values in zip(ids[sl], rows.tolist(), strict=True):
                            writer.writerow(
                                [
                                    seed,
                                    sid,
                                    view,
                                    method,
                                    *map(int, values[:4]),
                                    *values[4:],
                                ]
                            )
                progress.mark(f, {}, i, min(i + batch, len(ids)))
                print(
                    stage,
                    seed,
                    min(i + batch, len(ids)),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        temp.replace(final)
        progress.file.unlink(missing_ok=True)
    report(meta, out, base)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run(config())
