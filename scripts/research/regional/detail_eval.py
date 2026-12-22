"""Paired evaluation of matched output texture on frozen purification results."""

import csv
import time

import numpy as np
import pandas as pd
import torch
from adaptive_compare import measures
from adaptive_protocol import read
from adaptive_stats import paired
from context_probe import archive
from postprocess import inputs_and_context
from spatial_anchor import existing_image, reload_images
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.detail import DIMS, enhance, weights
from advpur.research.regional.progress import PairedProgress
from advpur.research.regional.routing import attention

COMPARE = [
    ("joint", "scatter"),
    ("joint", "rotate_a"),
    ("joint", "uniform"),
    ("joint", "local"),
    ("joint", "mean_a"),
    ("joint", "shift_a"),
    ("joint", "reverse_a"),
    ("joint", "rotate_s"),
    ("joint", "rotate_joint"),
    ("joint", "bright"),
    ("joint", "focus"),
    ("joint", "anchor"),
    ("scatter", "uniform"),
    ("local", "uniform"),
    ("uniform", "anchor"),
    ("focus", "h"),
    ("h_joint", "focus"),
    ("h_local", "h"),
    ("h_joint", "h_local"),
    ("h", "uniform"),
    ("h", "rotate_h"),
    ("h", "anchor"),
    ("focus", "rotate_h_focus"),
    ("focus", "bright_focus"),
    ("focus", "center_focus"),
    ("focus", "uniform"),
    ("focus", "scatter"),
    ("focus", "anchor"),
    ("h_joint", "uniform"),
    ("focus_matched", "joint_matched"),
]


def image_source(cfg, meta, base, settings):
    tag = settings["parent"]
    stage = settings["stage"]
    lookup = {
        "floor": base,
        "ddim": resolve_path(cfg["consistency"]["output"]) / "classification",
        "learned": resolve_path(cfg["learned"]["output"]),
        "short": resolve_path(cfg["vp_study"]["output"]) / "short",
        "unit": resolve_path(cfg["vp_study"]["output"]) / "unit",
    }
    path = lookup[tag] / stage
    model = read(path / "protocol.json")
    view_list = model["views"]
    if (
        any(meta[k] != model[k] for k in ["ids", "data", "classifier", "batch"])
        or meta["reference_sha256"] != model["labels_sha256"]
        or model["seeds"] != settings[stage + "_seeds"]
        or meta.get("cache") != model.get("cache")
        or model["lock"]["prior"] != cfg["adaptive"]["models"]["bridge"]["sha256"]
        or model["lock"]["model"] != "bridge"
        or not set(view_list).issubset(meta["views"])
    ):
        raise ValueError("Different detail input protocol")
    anchor = "floor_uniform" if tag == "floor" else "attention"
    meta.update(
        parent=tag,
        anchor=anchor,
        stage=stage,
        views=view_list,
        settings=settings,
        lock=model["lock"],
        parent_protocol=file_hash(path / "protocol.json"),
        methods=settings["methods"],
        scope="post hoc detail redistribution",
    )
    if (tag == "ddim" and model["tag"] != "original") or (
        tag not in ("floor", "ddim") and model["tag"] != tag
    ):
        raise ValueError("Wrong parent sampler")
    if tag != "floor":
        meta.pop("anchors")
    return path


def verify_prediction(meta, path, seed, frame):
    keys = ["sample", "view"]
    file = path / f"pred_{seed}.csv"
    if meta["parent"] == "floor":
        check = (path / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
        for f in (file, path / "protocol.json"):
            if f"{file_hash(f)}  {f.name}" not in check:
                raise ValueError("Original results changed")
    ref = pd.read_csv(file)
    ref = ref[ref.method == meta["anchor"]].set_index(keys).sort_index()
    anchor = frame[frame.method == "anchor"].set_index(keys).sort_index()
    if not ref.index.equals(anchor.index) or len(ref) != len(meta["ids"]) * len(
        meta["views"]
    ):
        raise ValueError("Anchor IDs differ")
    np.testing.assert_array_equal(ref[["pred", "label"]], anchor[["pred", "label"]])
    np.testing.assert_allclose(
        ref[["asc_cos", "mse"]], anchor[["asc_cos", "mse"]], rtol=1e-5, atol=1.0e-7
    )
    print("Parent replay", seed, len(ref), flush=True)


def images(cfg, meta, path, seed):
    if meta["parent"] == "floor":
        values, info = reload_images(cfg, meta["stage"], seed, meta["ids"])
        if info["source_protocol"] != meta["parent_protocol"]:
            raise ValueError("Wrong floor output")
        return values
    values = {}
    for view in meta["views"]:
        p = existing_image(path, seed, view, meta["anchor"])
        if p is None:
            raise ValueError(f"Missing image for {view} {seed}")
        a = np.load(p, allow_pickle=False)
        if a.shape != (len(meta["ids"]), 1, 128, 128) or a.dtype != np.float32:
            raise ValueError("Wrong output tensor")
        values[view] = torch.from_numpy(a)
    return values


def report(df, meta, base, out, seeds):
    keys = ["seed", "sample", "view", "method"]
    wanted = pd.MultiIndex.from_product(
        [seeds, meta["ids"], meta["views"], meta["methods"]], names=keys
    )
    if (
        df.duplicated(keys).any()
        or len(df) != len(wanted)
        or len(wanted.difference(df.set_index(keys).index))
        or df.groupby("sample").label.nunique().max() != 1
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or df.abs_error.max() > 2.0e-5
    ):
        raise ValueError("Incomplete grid or unequal post-clipping RMS")
    out.mkdir(exist_ok=True)
    angles = (
        pd.read_csv(base / "azimuths.csv", index_col="sample")
        if meta["stage"] == "primary"
        else None
    )
    for key in ["pred", "old"] if angles is None else ["pred"]:
        prefix = "" if key == "pred" else "old_"
        table = df.assign(correct=(df.label == df[key]).astype(int)).pivot(
            index=["method", "seed", "sample"], columns="view", values="correct"
        )[meta["views"]]
        table["all"] = table.min(axis=1)
        table.groupby(["method", "seed"]).sum().to_csv(out / (prefix + "counts.csv"))
        acc = 100 * table.groupby("method").mean()
        acc.to_csv(out / (prefix + "accuracy.csv"))
        print(prefix, acc.round(3).to_string(), flush=True)
        comparisons = [
            (a, b) for a, b in COMPARE if a in meta["methods"] and b in meta["methods"]
        ]
        paired(table, comparisons, angles).to_csv(
            out / (prefix + "paired.csv"), index=False
        )
    df.groupby(["method", "view"]).agg(
        rms=("rms", "mean"),
        max_error=("abs_error", "max"),
        asc_cos=("asc_cos", "mean"),
        asc_mse=("asc_mse", "mean"),
        mse=("mse", "mean"),
        edit=("edit", "mean"),
    ).to_csv(out / "quality.csv")
    archive(out)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s = cfg["detail"]
    stage = s["stage"]
    base, meta, clf, old, views, labels, heat, net = inputs_and_context(cfg, stage)
    source = image_source(cfg, meta, base, s)
    dest = resolve_path(s["output"]) / s["parent"] / stage
    dest.mkdir(exist_ok=True, parents=True)
    protocol = dest / "protocol.json"
    if protocol.exists() and read(protocol) != meta:
        raise ValueError("Changed postprocessing protocol")
    record(protocol, meta)
    if (
        stage == "primary"
        and not (dest.parent / "validation/summary/accuracy.csv").is_file()
    ):
        raise ValueError("Complete validation first")
    start = time.monotonic()
    frames = []
    batch = meta["batch"]
    for seed in meta["seeds"]:
        final = dest / f"pred_{seed}.csv"
        saved = images(cfg, meta, source, seed)
        if not final.exists():
            tmp = final.with_suffix(".pending")
            progress = PairedProgress(tmp, file_hash(protocol))
            progress.validate({}, len(labels), batch)
            with tmp.open(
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
                            "old",
                            "rms",
                            "abs_error",
                            "asc_cos",
                            "asc_mse",
                            "mse",
                            "edit",
                        ]
                    )
                for i in range(0, len(labels), batch):
                    sl = slice(i, i + batch)
                    ref = views["clean"][sl].cuda()
                    if i < progress.completed:
                        continue
                    y = labels[sl].cuda()
                    h = heat[sl].cuda()
                    for view in meta["views"]:
                        x = views[view][sl].cuda()
                        z = saved[view][sl].cuda()
                        w = weights(x, net(x), attention(clf, x))
                        uniform = enhance(z, None, s["gain"])

                        def rms(v, baseline=z):
                            return 255 * (v - baseline).square().mean(DIMS).sqrt()

                        goal = rms(uniform)
                        values = []
                        for k in meta["methods"]:
                            v = (
                                z
                                if k == "anchor"
                                else uniform
                                if k == "uniform"
                                else enhance(z, w[k], s["gain"])
                            )
                            delta = rms(v)
                            err = (delta - goal).abs() if k != "anchor" else delta
                            stats = measures(v, x, ref, h, z, goal)
                            pred = clf(v).argmax(1)
                            pred2 = (
                                old(v).argmax(1)
                                if old is not None
                                else torch.full_like(y, -1)
                            )
                            values.append(
                                torch.stack(
                                    [
                                        y,
                                        pred,
                                        pred2,
                                        delta,
                                        err,
                                        stats["asc_cos"],
                                        stats["asc_mse"],
                                        stats["mse"],
                                        stats["edit"],
                                    ],
                                    1,
                                )
                            )
                        obs = torch.stack(values)
                        if not obs.isfinite().all() or obs[:, :, 4].max() > 2.0e-5:
                            raise ValueError(
                                f"RMS mismatch {obs[:, :, 4].max().item()}"
                            )
                        for method, rows in zip(
                            meta["methods"], obs.tolist(), strict=True
                        ):
                            for sid, row in zip(meta["ids"][sl], rows, strict=True):
                                writer.writerow(
                                    [
                                        seed,
                                        sid,
                                        view,
                                        method,
                                        *map(int, row[:3]),
                                        *row[3:],
                                    ]
                                )
                    progress.mark(f, {}, i, min(i + batch, len(labels)))
                    print(
                        meta["parent"],
                        stage,
                        seed,
                        min(i + batch, len(labels)),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            tmp.replace(final)
            progress.file.unlink(missing_ok=True)
        frame = pd.read_csv(final)
        verify_prediction(meta, source, seed, frame)
        frames.append(frame)
        if stage == "primary" and len(frames) == 1:
            report(frame, meta, base, dest / "first", [seed])
    report(
        pd.concat(frames, ignore_index=True),
        meta,
        base,
        dest / "summary",
        meta["seeds"],
    )
    archive(dest)


if __name__ == "__main__":
    main()
