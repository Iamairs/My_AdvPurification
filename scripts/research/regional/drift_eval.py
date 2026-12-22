"""Apply frozen local representation evidence under the same mean DDIM timing."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_report import METRICS, validate
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from adaptive_stats import paired
from cross_compare import policy
from drift_audit import verify_selection
from drift_fit import load_drift, setup
from study import record
from train import config
from zone_eval import output_row, read_baseline

from advpur.common.artifacts import file_hash
from advpur.research.regional.adaptive import sample
from advpur.research.regional.drift import drift_layouts, observed_attention, stages
from advpur.research.regional.policies import times
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.routing import allocate, attention

PAIRS = [
    ("attention", "uniform"),
    ("drift", "uniform"),
    ("drift", "drift_shift"),
    ("joint_drift", "uniform"),
    ("joint_drift", "joint"),
    ("joint_drift", "attention"),
    ("joint_drift", "joint_shift"),
    ("joint_guard", "joint_drift"),
    ("joint_guard", "attention"),
]


def summarize(df, meta, root, base):
    validate(df, meta)
    spread = df.pivot(
        index=["sample", "seed", "view"], columns="method", values="std_T"
    )
    if (spread.drift - spread.drift_shift).abs().max() > 1e-4:
        raise ValueError("Shift did not preserve local dispersion")
    wide = df.pivot(
        index=["method", "seed", "sample"], columns="view", values="correct"
    )[meta["views"]]
    wide["all"] = wide.min(axis=1)
    wide.groupby(["method", "seed"]).sum().to_csv(root / "counts.csv")
    result = 100 * wide.groupby("method").mean()
    result.to_csv(root / "accuracy.csv")
    angles = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if meta["stage"] == "primary"
        else None
    )
    paired(wide, PAIRS, angles).to_csv(root / "paired.csv", index=False)
    df.groupby(["method", "view"])[METRICS].mean().to_csv(root / "quality.csv")
    print(result.round(3).to_string(), flush=True)
    files = sorted(root.glob("*.csv")) + [root / "protocol.json"]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


@torch.no_grad()
def main():
    cfg = config()
    s, base = setup(cfg)
    stage = s["stage"]
    if stage not in ("validation", "primary"):
        raise ValueError("Invalid stage")
    _, common = adaptive_setup(cfg)
    root = base / "classification" / stage
    root.mkdir(exist_ok=True, parents=True)
    lock = verify_selection(base, cfg)
    predictor, digest = load_drift(cfg)
    source = common / stage
    orig = read(source / "protocol.json")
    model, spatial, spec = policy(cfg)
    chosen = lock["method"]
    anchor = orig["lock"]
    clf, views, y, ids, meta = inputs(cfg, stage)
    seeds = s["seeds"][stage]
    heat, ref_hash = references(cfg, meta["split"], ids)
    if (
        any(
            spec["lock"][k] != anchor[k]
            for k in (
                "grid",
                "prior",
                "classifier",
                "model_hashes",
                "high",
                "gate",
                "eta",
            )
        )
        or digest != lock["model"]
        or list(ids) != orig["ids"]
        or list(views) != orig["views"]
        or orig["seeds"][: len(seeds)] != seeds
        or ref_hash != orig["labels_sha256"]
        or any(orig.get(k) != meta.get(k) for k in ("data", "cache", "classifier"))
        or set(ids) & set(read(base / "fit.json")["ids"])
    ):
        raise ValueError("Changed anchor or training resources")
    batch = orig["batch"]
    baseline = {}
    hashes = {}
    for seed in seeds:
        baseline[seed], hashes[str(seed)] = read_baseline(source, seed, s)
    grid = anchor["grid"]
    meta.update(
        ids=list(ids),
        views=list(views),
        seeds=seeds,
        stage=stage,
        methods=[*s["anchors"], *s["layouts"]],
        lock=anchor,
        selection=lock,
        spatial=spec["net"],
        batch=batch,
        labels_sha256=ref_hash,
        baseline=hashes,
        nfe=len(grid) - 1,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        amp="BF16 DDIM only",
        scope="exploratory feature drift",
    )
    record_file = root / "protocol.json"
    if record_file.exists() and read(record_file) != meta:
        raise ValueError("Protocol mismatch at destination")
    record(record_file, meta)
    frames = []
    start = time.monotonic()
    for seed in seeds:
        obs = baseline[seed]
        final = root / f"pred_{seed}.csv"
        if not final.exists():
            tmp = final.with_suffix(".pending")
            streams = noise_stream(seed)
            reference = obs[obs.method == "attention"].set_index(["view", "sample"])
            progress = PairedProgress(tmp, file_hash(record_file))
            progress.validate({}, len(ids), batch)
            with tmp.open(
                "a" if progress.completed else "w", encoding="utf8", newline=""
            ) as f:
                writer = csv.writer(f)
                if not progress.completed:
                    writer.writerow(obs.columns)
                for i in range(0, len(ids), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    h = heat[sl].cuda()
                    yy = y[sl].cuda()
                    draws = noise(ref, streams, grid)
                    if i < progress.completed:
                        continue
                    for view, tensor in views.items():
                        x = tensor[sl].cuda()
                        features = stages(clf, x)
                        att = observed_attention(features)
                        g = model.evidence(x)[0]["texture"]
                        raw = clf(x).argmax(1)
                        a = predictor(features)[chosen]
                        scatter = spatial(x)["scatter"]
                        layouts = drift_layouts(att, a, scatter)
                        if i == 0:
                            torch.testing.assert_close(
                                att, attention(clf, x), atol=0, rtol=0
                            )
                            t = times(
                                g, allocate(att, x.shape[-2:]), anchor["high"], grid[0]
                            )
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z = sample(
                                    model.prior, x, t, grid, draws, anchor["eta"]
                                )
                            check = reference.loc[view].loc[list(ids[sl])]
                            if not np.array_equal(
                                clf(z).argmax(1).cpu().numpy(), check.pred.to_numpy()
                            ):
                                raise ValueError("Baseline replay differs")
                            np.testing.assert_allclose(
                                (z - ref).square().mean((1, 2, 3)).cpu().numpy(),
                                check.mse,
                                rtol=1e-5,
                                atol=1e-8,
                            )
                        for k in s["layouts"]:
                            t = times(g, layouts[k], anchor["high"], grid[0])
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                z = sample(
                                    model.prior, x, t, grid, draws, anchor["eta"]
                                )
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
                    progress.mark(f, {}, i, min(i + batch, len(ids)))
                    print(
                        stage,
                        seed,
                        min(i + batch, len(ids)),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            tmp.replace(final)
            progress.file.unlink(missing_ok=True)
        frames.extend([obs, pd.read_csv(final)])
    summarize(pd.concat(frames, ignore_index=True), meta, root, common)


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
