"""Preserve radial location or nominal noise power when testing spatial dependence."""

import csv
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_report import LOGITS, METRICS, validate
from adaptive_screen import get_prior
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stats import paired
from study import record
from train import config
from train_suspicion import load_split
from train_texture import load_texture
from vp_select import check_files
from zone_eval import output_row, read_baseline

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import priorities, times
from advpur.research.regional.position import position_controls, template, time_variance
from advpur.research.regional.progress import PairedProgress


def import_first(root, meta):
    """Reuse exactly the original field and observations, never refit on test."""
    r = meta["config"]["position"]
    source = resolve_path(r["first"])
    names = ["pred_8741.csv", "maps.csv"]
    check_files(source, [*names, "protocol.json", "template.npy"])
    original = read(source / "protocol.json")
    original_spec = original["config"]["position"]
    if (
        original["seeds"] != [8741]
        or meta["seeds"] != [8741, 8742, 8743]
        or original["stage"] != "primary"
        or resolve_path(original_spec["output"]) / "primary" != source
        or r["seeds"]["validation"] != original_spec["seeds"]["validation"]
        or any(r[k] != original_spec[k] for k in ["comparisons", "anchors", "stage"])
        or original["parent_predictions"]["8741"] != meta["parent_predictions"]["8741"]
        or any(
            meta[k] != v
            for k, v in original.items()
            if k not in ["config", "seeds", "parent_predictions"]
        )
        or {
            **meta["config"],
            "position": original_spec,
            "config_source": original["config"]["config_source"],
        }
        != original["config"]
    ):
        raise ValueError("Different first-seed position experiment")
    for name in names:
        dest = root / name
        if not dest.exists():
            tmp = dest.with_suffix(".copy")
            shutil.copyfile(source / name, tmp)
            tmp.replace(dest)
        if file_hash(dest) != file_hash(source / name):
            raise ValueError("Different first-seed observations")
    meta["first_manifest"] = file_hash(source / "SHA256SUMS")
    print("Verified original seed 8741 and position maps", flush=True)


def metrics(obs, fields, controls, ref, heat, alpha):
    dims = (1, 2, 3)
    w = fields["attention"]
    rotated = w.flip((-1, -2))
    power = time_variance(obs, alpha).mean(dims)

    def avg(x):
        return x.mean(dims)

    def weighted(x):
        return (x * heat).sum(dims) / heat.sum(dims)

    def cosine(x):
        return F.cosine_similarity(w.flatten(1), x.flatten(1))

    result = {
        "attention_clean_cos": cosine(ref),
        "attention_rotated_cos": cosine(rotated),
        "variance_attention": power,
        "variance_uniform": avg(time_variance(obs.mean(dims, keepdim=True), alpha)),
        "abs_power_error": (
            power - avg(time_variance(controls["same_power"], alpha))
        ).abs(),
        "same_power_time_shift": avg(controls["same_power"] - obs),
    }
    for k, x in {**fields, "rotated": rotated}.items():
        result[k + "_relax_weighted"] = weighted(x)
        result[k + "_rms"] = avg(x.square()).sqrt()
    for k in ("template", "center", "shift"):
        result[k + "_cos"] = cosine(fields[k])
    return result


def report(meta, root, base, df, stats):
    power = df[df.method == "same_power"]
    subset = [k for k in meta["methods"] if k != "same_power"]
    validate(df[df.method != "same_power"], dict(meta, methods=subset))
    if (
        len(power) != len(meta["ids"]) * len(meta["views"]) * len(meta["seeds"])
        or power.duplicated(["sample", "seed", "view"]).any()
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or not (power.pred == power[LOGITS].values.argmax(1)).all()
        or (power.correct != (power.pred == power.label)).any()
        or df.groupby("sample").label.nunique().max() != 1
        or df.groupby(["sample", "view"]).raw_pred.nunique().max() != 1
        or power.std_T.max() > 1e-4
        or len(stats) != len(meta["ids"]) * len(meta["views"])
        or stats.duplicated(["sample", "view"]).any()
        or not np.isfinite(stats.select_dtypes("number")).all().all()
        or stats.abs_power_error.max() > 2e-6
    ):
        raise ValueError("Position or power observations are inconsistent")
    shifts = df.pivot(
        index=["view", "sample", "seed"], columns="method", values="std_T"
    )
    if (shifts.attention - shifts.rotated).abs().max() > 1e-4:
        raise ValueError("Different dispersion")
    table = df.pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )[meta["views"]]
    if table.isna().any().any():
        raise ValueError("Incomplete paired data")
    table["all"] = table.min(axis=1)
    table.groupby(["method", "seed"]).sum().to_csv(root / "counts.csv")
    acc = table.groupby("method").mean() * 100
    acc.to_csv(root / "accuracy.csv")
    angles = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if meta["stage"] == "primary"
        else None
    )
    pairs = [
        ("attention", k)
        for k in ("template", "rotated", "same_power", "shift", "center", "uniform")
    ]
    pairs += [(k, "uniform") for k in ("template", "rotated", "same_power")]
    paired(table, pairs, angles).to_csv(root / "paired.csv", index=False)
    df.groupby(["method", "view"])[METRICS].mean().to_csv(root / "quality.csv")
    stats.groupby("view").mean(numeric_only=True).to_csv(root / "maps_summary.csv")
    print(acc.round(3).to_string(), flush=True)
    files = sorted(root.glob("*.csv")) + [root / "protocol.json", root / "template.npy"]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    r = cfg["position"]
    stage = r["stage"]
    maps_only = r.get("maps_only", False)
    root = resolve_path(r["output"]) / stage
    root.mkdir(exist_ok=True, parents=True)
    _, base = adaptive_setup(cfg)
    source = base / stage
    parent = read(source / "protocol.json")
    clf, views, y, ids, meta = inputs(cfg, stage)
    lock = parent["lock"]
    train, _, train_ids, training = load_split(cfg, "train")
    texture, digest = load_texture(cfg, cfg["texture"]["seeds"][0])
    heat, refhash = references(cfg, meta["split"], ids)
    seeds = r["seeds"][stage]
    model = get_prior(cfg, lock["model"])
    alpha = torch.as_tensor(
        model.process.alphas_cumprod[: lock["grid"][0]],
        device="cuda",
        dtype=torch.float32,
    )
    if (
        set(train_ids) & set(ids)
        or list(ids) != parent["ids"]
        or list(views) != parent["views"]
        or refhash != parent["labels_sha256"]
        or meta["classifier"] != parent["classifier"]
        or lock["model_hashes"]["texture"] != digest
        or seeds != parent["seeds"][: len(seeds)]
        or cfg["adaptive"]["models"][lock["model"]]["sha256"] != lock["prior"]
        or len(train_ids) != 2334
        or lock["high"] != 150
        or lock["eta"] != 0
    ):
        raise ValueError("Training/test split or base model changed")
    batch = parent["batch"]
    field = template(train, clf, batch)
    path = root / "template.npy"
    if path.exists() and not np.array_equal(
        field.cpu().numpy(), np.load(path, allow_pickle=False)
    ):
        raise ValueError("Different training template")
    if not path.exists():
        np.save(path, field.cpu().numpy(), allow_pickle=False)
    del train
    parent_obs = {}
    hashes = {}
    if not maps_only:
        for seed in seeds:
            parent_obs[seed], hashes[str(seed)] = read_baseline(source, seed, r)
    meta.update(
        stage=stage,
        ids=list(ids),
        seeds=seeds,
        views=list(views),
        methods=[*r["anchors"], *r["comparisons"]],
        parent_predictions=hashes,
        parent_sha=file_hash(source / "protocol.json"),
        lock=lock,
        training=training,
        template=file_hash(path),
        batch=batch,
        nfe=len(lock["grid"]) - 1,
        labels_sha256=refhash,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        scope="post hoc centered crop controls",
    )
    protocol = root / ("maps_protocol.json" if maps_only else "protocol.json")
    if "first" in r:
        if maps_only:
            raise ValueError("The first experiment already contains the maps")
        import_first(root, meta)
    if protocol.exists() and read(protocol) != meta:
        raise ValueError("Different position study")
    record(protocol, meta)
    history = []
    start = time.monotonic()
    grid = lock["grid"]
    for seed in seeds:
        final = root / f"pred_{seed}.csv"
        if maps_only or not final.exists():
            streams = noise_stream(seed)
            stats = []
            tmp = final.with_suffix(".pending")
            if not maps_only:
                progress = PairedProgress(tmp, file_hash(protocol))
                progress.validate({}, len(ids), batch)
                stream = tmp.open(
                    "a" if progress.completed else "w", encoding="utf8", newline=""
                )
                writer = csv.writer(stream)
                if not progress.completed:
                    writer.writerow(parent_obs[seed].columns)
            try:
                for i in range(0, len(ids), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    h = heat[sl].cuda()
                    yy = y[sl].cuda()
                    clean = priorities(ref, clf)["attention"]
                    rng = noise(ref, streams, grid)
                    done = not maps_only and i < progress.completed
                    if done and seed != seeds[0]:
                        continue
                    for view, v in views.items():
                        x = v[sl].cuda()
                        g = texture(x)[0].sigmoid()
                        fields = priorities(x, clf)
                        fields = {
                            k: fields[k] for k in ("attention", "shift", "center")
                        }
                        fields["template"] = field.expand_as(x)
                        w = fields["attention"]
                        obs = times(g, w, lock["high"], grid[0])
                        controls = position_controls(g, w, field, alpha)
                        if seed == seeds[0]:
                            met = metrics(obs, fields, controls, clean, h, alpha)
                            arr = torch.stack(list(met.values()), 1).tolist()
                            stats.extend(
                                [sid, view, *row]
                                for sid, row in zip(ids[sl], arr, strict=True)
                            )
                        if maps_only or done:
                            continue
                        raw = clf(x).argmax(1)
                        for k, t in controls.items():
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z = sample(model, x, t, grid, rng, lock["eta"])
                            writer.writerows(
                                output_row(
                                    seed,
                                    ids[sl],
                                    view,
                                    k,
                                    x,
                                    z,
                                    clf,
                                    raw,
                                    yy,
                                    t,
                                    g,
                                    ref,
                                    h,
                                )
                            )
                    if not maps_only and not done:
                        progress.mark(stream, {}, i, min(i + batch, len(ids)))
                        print(
                            stage,
                            seed,
                            min(i + batch, len(ids)),
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )
            finally:
                if not maps_only:
                    stream.close()
            if stats:
                table = pd.DataFrame(stats, columns=["sample", "view", *met])
                if (
                    table.abs_power_error.max() > 2e-6
                    or not np.isfinite(table.select_dtypes("number")).all().all()
                ):
                    raise ValueError("Invalid power matching")
                table.to_csv(root / "maps.csv", index=False)
                avg = table.groupby("view").mean(numeric_only=True)
                avg.to_csv(root / "maps_summary.csv")
                print(avg.T.round(5).to_string(), flush=True)
            if maps_only:
                return
            tmp.replace(final)
            progress.file.unlink(missing_ok=True)
        history.extend([parent_obs[seed], pd.read_csv(final)])
    report(
        meta,
        root,
        base,
        pd.concat(history, ignore_index=True),
        pd.read_csv(root / "maps.csv"),
    )


if __name__ == "__main__":
    main()
