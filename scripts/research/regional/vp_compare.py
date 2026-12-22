"""Matched spatial and uniform VP trajectories on the frozen comparison cohorts."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_report import LOGITS, METRICS, validate
from adaptive_screen import get_prior
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise_stream
from adaptive_stats import paired
from cross_compare import enhanced, policy
from study import record
from train import config
from vp_grid import setup
from vp_select import check_files, resources, specification

from advpur.common.artifacts import file_hash
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.reverse_vp import draws, reverse
from advpur.research.regional.vp_policy import fields, release


def selected(cfg, tag):
    s, root = setup(cfg)
    settings = cfg["vp_compare"]
    if tag == "smoke":
        return specification(cfg, "bridge", "coarse", 60, tag)
    if tag not in ("short", "unit"):
        raise ValueError("Expected a frozen VP candidate")
    check_files(root / "select", ["selection.json", "summary.csv", "protocol.json"])
    lock = read(root / "select/selection.json")
    spec = lock[tag]
    if (
        lock["max_time"] != settings["keep_steps"]
        or lock["classifier"] != cfg["classifier"]["sha256"]
        or lock["validation_sha256"] != file_hash(root / "select/summary.csv")
        or spec
        != specification(
            cfg, spec["model"], spec["grid"], spec["high"], spec["candidate"]
        )
        or s["clean_floor"] != spec["floor"]
    ):
        raise ValueError("Inconsistent VP selection or schedule")
    return spec


def layouts_for_seed(r, tag, stage, seed):
    if tag == "smoke":
        return r["layouts"]["short"]
    if stage == "primary" and seed != r["seeds"][stage][0]:
        return r["repeat"]
    return r["layouts"][tag]


def variants(layouts, adjust):
    return [
        k + s
        for k in layouts
        for s in (["", "_gain", "_protect", "_both"] if k in adjust else [""])
    ]


def comparisons(methods):
    rows = [("attention", "uniform")]
    for name in ("fixed", "shift", "center", "zone", "joint", "guard"):
        if name in methods:
            rows.extend([("attention", name), (name, "uniform")])
    if "zone_shift" in methods:
        rows.append(("zone", "zone_shift"))
    if "guard" in methods:
        rows.append(("guard", "joint"))
    for suff in ("_gain", "_protect", "_both"):
        if "attention" + suff in methods:
            rows.extend((name + suff, name) for name in ("attention", "uniform"))
            rows.append(("attention" + suff, "uniform" + suff))
    return rows


def summary(frame, meta, seed_list, methods, out, angles, pairs=None):
    df = frame[frame.method.isin(methods) & frame.seed.isin(seed_list)].copy()
    validate(df, dict(meta, seeds=seed_list, methods=methods))
    if "zone_shift" in methods:
        spread = df.pivot(
            index=["sample", "view", "seed"], columns="method", values="std_T"
        )
        if (spread.zone - spread.zone_shift).abs().max() > 1e-4:
            raise ValueError("Invalid shift control")
    out.mkdir(exist_ok=True)

    def by_classifier(tab, stem):
        table = tab.pivot(
            index=["method", "seed", "sample"], columns="view", values="correct"
        )[meta["views"]]
        if "clean" in meta["views"]:
            table["all"] = table.min(axis=1)
        counts = table.groupby(["method", "seed"]).sum()
        counts["n"] = len(meta["ids"])
        counts.to_csv(out / f"{stem}_counts.csv")
        scores = 100 * table.groupby("method").mean()
        scores.to_csv(out / f"{stem}_accuracy.csv")
        print(stem, scores.round(3).to_string(), flush=True)
        paired(table, comparisons(methods) if pairs is None else pairs, angles).to_csv(
            out / f"{stem}_paired.csv", index=False
        )

    by_classifier(df, "single")
    if meta["stage"] == "validation":
        old = df.assign(correct=(df.source_pred == df.label).astype(int))
        by_classifier(old, "old")
    if len(seed_list) > 1:
        agg = (
            df.groupby(["method", "view", "sample", "label"])[LOGITS]
            .mean()
            .reset_index()
        )
        agg["seed"] = -1
        agg["correct"] = (agg[LOGITS].to_numpy().argmax(1) == agg.label).astype(int)
        by_classifier(agg, "ensemble")
    df.groupby(["method", "view"])[METRICS].mean().to_csv(out / "quality.csv")
    df.drop_duplicates(["sample", "view"]).assign(
        ok=lambda t: t.label == t.raw_pred
    ).groupby("view").ok.agg(["sum", "size", "mean"]).to_csv(out / "raw.csv")
    files = (
        sorted(out.glob("*.csv"))
        + [out.parent / "protocol.json"]
        + [out.parent / f"pred_{seed}.csv" for seed in seed_list]
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.relative_to(out.parent)}\n" for p in files),
        encoding="utf8",
    )


def storage(root, seed, views, layouts, *, resume=False):
    out = root / f"images_{seed}"
    out.mkdir(exist_ok=True)
    arrays = {}
    for view, x in views.items():
        for name in layouts:
            arrays[view, name] = np.lib.format.open_memmap(
                out / f"{view}_{name}.npy",
                mode="r+" if resume else "w+",
                dtype=np.float32,
                shape=tuple(x.shape),
            )
    return arrays


def record_arrays(root, seed, arrays, pred):
    out = root / f"images_{seed}"
    for arr in arrays.values():
        arr.flush()
    names = [f"{view}_{key}.npy" for view, key in arrays]
    record(
        out / "manifest.json",
        {
            "images": {name: file_hash(out / name) for name in names},
            "pred_sha256": file_hash(pred),
            "protocol_sha256": file_hash(root / "protocol.json"),
        },
    )


def evaluate_seed(common, meta, models, views, y, heat, seed, root, start):
    clf, old, prior, tex, spatial = models
    ids = meta["ids"]
    batch = meta["batch"]
    spec = meta["lock"]
    layouts = meta["layouts"][str(seed)]
    names = meta["save_images"]
    streams = noise_stream(seed)
    path = root / f"pred_{seed}.csv"
    temp = path.with_suffix(".pending")
    progress = PairedProgress(temp, file_hash(root / "protocol.json"))
    arrays = storage(root, seed, views, names, resume=bool(progress.completed))
    progress.validate(arrays, len(ids), batch)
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
                    "correct",
                    "raw_pred",
                    "source_pred",
                    *["mean_T", "std_T", "gate", "mse", "edit", "asc_cos", "asc_mse"],
                    *LOGITS,
                ]
            )
        for i in range(0, len(ids), batch):
            sl = slice(i, i + batch)
            yy = y[sl].cuda()
            ref = views["clean"][sl].cuda()
            h = heat[sl].cuda()
            rng = draws(ref, meta["steps"], *streams)
            if i < progress.completed:
                continue
            for view, tensor in views.items():
                x = tensor[sl].cuda()
                raw = clf(x).argmax(1)
                g = tex(x)[0].sigmoid()
                maps = spatial(x)
                for k, field in fields(x, clf, maps, layouts).items():
                    t, level = release(spec, g, field, k)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = reverse(prior, x, spec["mesh"], rng, times=t)
                    if k in names:
                        arrays[view, k][sl] = z.float().cpu().numpy()
                    for suffix, result in enhanced(z, x, maps, common):
                        m = measures(result, x, ref, h, t, level)
                        logits = clf(result)
                        pred = logits.argmax(1)
                        other = (
                            old(result).argmax(1)
                            if old is not None
                            else torch.full_like(pred, -1)
                        )
                        vals = torch.stack(
                            [yy, pred, pred == yy, raw, other, *m.values()], 1
                        )
                        data = torch.cat([vals, logits], 1)
                        if not data.isfinite().all():
                            raise ValueError("Invalid VP predictions")
                        for sid, row in zip(ids[sl], data.tolist(), strict=True):
                            writer.writerow(
                                [
                                    seed,
                                    sid,
                                    view,
                                    k + suffix,
                                    *map(int, row[:5]),
                                    *row[5:],
                                ]
                            )
                        if k not in meta["adjust"]:
                            break
            progress.mark(f, arrays, i, min(i + batch, len(ids)))
            print(
                meta["tag"],
                meta["stage"],
                seed,
                min(i + batch, len(ids)),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    record_arrays(root, seed, arrays, temp)
    temp.replace(path)
    progress.file.unlink(missing_ok=True)


def verify_anchor(table, meta, root):
    if meta["stage"] != "validation" or meta["tag"] == "smoke":
        return
    candidate = meta["lock"]["candidate"]
    fname = f"pred_{candidate}.csv"
    check_files(root / "select", [fname])
    ref = pd.read_csv(root / "select" / fname)
    keys = ["seed", "sample", "view"]
    expected = ref[ref.method == "uniform"].set_index(keys).sort_index()
    obs = table[table.method == "uniform"].set_index(keys).sort_index()
    if (
        not obs.index.equals(expected.index)
        or (expected.target != obs.pred).any()
        or (expected.source != obs.source_pred).any()
    ):
        raise ValueError("Different VP validation predictions")
    np.testing.assert_allclose(expected.mse, obs.mse, rtol=1e-5, atol=1e-8)
    print("Uniform replay verified", len(obs), flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    _, root = setup(cfg)
    _, base = adaptive_setup(cfg)
    r = cfg["vp_compare"]
    stage, tag, phase = r["stage"], r["path"], r.pop("phase")
    if (
        stage not in ("validation", "primary")
        or phase not in ("first", "complete")
        or (tag == "smoke" and stage != "validation")
    ):
        raise ValueError("Invalid comparison phase")
    spec = selected(cfg, tag)
    out = root / tag / stage
    out.mkdir(exist_ok=True, parents=True)
    tex, digest = resources(cfg)
    # Retrieve frozen postprocessing rules from the earlier validation-only selection.
    base_model, spatial, post = policy(cfg)
    del base_model
    if tag != "smoke" and digest != read(root / "select/selection.json")["texture"]:
        raise ValueError("Gate differs")
    prior = get_prior(cfg, spec["model"])
    clf, views, y, ids, meta = inputs(cfg, stage)
    old = None
    if stage == "validation":
        views.pop("half")
        old, info = load_classifier(
            cfg["adaptive"]["source_classifier"],
            "cuda",
            expected_classes=meta["data"]["classes"],
        )
        if meta["source"] != info["sha256"]:
            raise ValueError("Unexpected validation source")
    if tag == "smoke":
        views = {k: v[:3] for k, v in views.items()}
        y, ids = y[:3], ids[:3]
    seeds = r["seeds"][stage]
    keep = seeds[:1] if stage == "primary" and phase == "first" else seeds
    heat, digest_ref = references(cfg, meta["split"], ids)
    layouts = {str(seed): layouts_for_seed(r, tag, stage, seed) for seed in seeds}
    meta.update(
        tag=tag,
        stage=stage,
        seeds=seeds,
        ids=list(ids),
        views=list(views),
        batch=cfg["adaptive"]["batch"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        amp="BF16 denoiser only",
        layouts=layouts,
        lock=spec,
        selection=None if tag == "smoke" else file_hash(root / "select/selection.json"),
        steps=r["keep_steps"],
        adjust=r["adjust"],
        postprocess=post,
        texture=digest,
        save_images=r["save_images"],
        labels_sha256=digest_ref,
        scope="smoke" if tag == "smoke" else "MSTAR VP spatial transfer",
    )
    path = out / "protocol.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Protocol changed")
    record(path, meta)
    models = (clf, old, prior, tex, spatial)
    frames = []
    start = time.monotonic()
    for seed in keep:
        file = out / f"pred_{seed}.csv"
        if not file.exists():
            evaluate_seed(post, meta, models, views, y, heat, seed, out, start)
        manifest = read(out / f"images_{seed}/manifest.json")
        if file_hash(file) != manifest["pred_sha256"] or manifest[
            "protocol_sha256"
        ] != file_hash(path):
            raise ValueError("Changed stored predictions")
        frame = pd.read_csv(file)
        methods = variants(layouts[str(seed)], r["adjust"])
        validate(frame, dict(meta, methods=methods, seeds=[seed]))
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    verify_anchor(data, meta, root)
    az = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if stage == "primary"
        else None
    )
    if stage == "primary":
        summary(
            frames[0],
            meta,
            seeds[:1],
            variants(layouts[str(seeds[0])], r["adjust"]),
            out / "first",
            az,
        )
    if len(keep) == len(seeds):
        summary(
            data,
            meta,
            keep,
            variants(layouts[str(seeds[-1])], r["adjust"]),
            out / "combined",
            az,
        )


if __name__ == "__main__":
    main()
