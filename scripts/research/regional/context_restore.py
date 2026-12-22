"""Offline same-chip repair diagnostics. Never used to purify an observation."""

import time

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_stats import bootstrap
from context_probe import archive, setup
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.context import center_mask, corner_mask


def calculate(df, angles, out):
    keys = ["method", "reference", "part", "sample"]
    levels = ["base", "inner", "outer", "both"]
    frame = df.pivot(index=keys, columns="view", values=levels)
    if frame.isna().any().any():
        raise ValueError("Incomplete same-chip restoration")
    for val in levels:
        frame[val, "all"] = frame[val].min(axis=1)
    frame = frame.sort_index(axis=1)
    means = []
    for (method, ref, part), group in frame.groupby(level=keys[:3]):
        az = angles.loc[group.index.get_level_values("sample")]
        for view in ("pgd", "autoattack", "all"):
            vals = group.xs(view, axis=1, level="view")[levels].copy()
            vals["inner_effect"] = 0.5 * (
                vals.inner - vals.base + vals.both - vals.outer
            )
            vals["outer_effect"] = 0.5 * (
                vals.outer - vals.base + vals.both - vals.inner
            )
            vals["interaction"] = vals.both - vals.outer - vals.inner + vals.base
            vals["inner_minus_outer"] = vals.inner - vals.outer
            if not np.allclose(
                vals.inner_effect + vals.outer_effect, vals.both - vals.base
            ):
                raise ValueError("Attribution does not reproduce endpoints")
            ci = bootstrap(
                100
                * vals[["inner_effect", "outer_effect", "inner_minus_outer"]].values,
                az["class"],
                np.floor(az.az / 30),
            )
            result = {
                "method": method,
                "reference": ref,
                "part": part,
                "view": view,
                "n": len(vals),
            }
            result.update({k: float(v) for k, v in (100 * vals.mean()).items()})
            for name, bounds in zip(
                ["inner_effect", "outer_effect", "inner_minus_outer"], ci, strict=True
            ):
                result[name + "_lo"], result[name + "_hi"] = bounds
            means.append(result)
    table = pd.DataFrame(means)
    table.to_csv(out / "summary.csv", index=False)
    print(
        table.query("view=='all' and reference=='paired'")
        .iloc[:, :11]
        .round(2)
        .to_string(index=False)
    )
    frame.columns = ["_".join(k) for k in frame.columns]
    frame.groupby(
        [
            *keys[:3],
            frame.index.get_level_values("sample")
            .str.split("/")
            .str[1]
            .rename("class"),
        ]
    ).mean().to_csv(out / "classes.csv")


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root, primary, meta = setup(cfg)
    path = root / "same_id"
    path.mkdir(exist_ok=True)
    clf, views, y, ids, source = inputs(cfg, "primary")
    if any(meta[k] != source[k] for k in ["ids", "classifier", "cache", "data"]):
        raise ValueError("Different primary chips")
    seed = s["seed"]
    path_pred = primary / f"pred_{seed}.csv"
    previous = pd.read_csv(path_pred)
    originals = previous[previous.method == "attention"].set_index(["view", "sample"])
    methods = ["uniform", "attention", "fixed"]
    frames = []
    start = time.monotonic()
    masks = {
        f"disk_{r}": center_mask(views["clean"][:1].cuda(), r, s["transition"])
        for r in s["radii"]
    }
    masks["except_corners"] = corner_mask(
        views["clean"][:1].cuda(), s["patch"], s["transition"]
    )
    for method in methods:
        outputs = {
            v: torch.from_numpy(
                np.load(existing_image(primary, seed, v, method), allow_pickle=False)
            ).cuda()
            for v in views
        }
        prior = previous[previous.method == method].set_index(["view", "sample"])
        for i in range(0, len(y), s["batch"]):
            sl = slice(i, i + s["batch"])
            names = list(ids[sl])
            yy = y[sl].cuda()
            clean = outputs["clean"][sl]
            correct = clf(clean).argmax(1)
            np.testing.assert_array_equal(
                correct.cpu().numpy(), prior.loc["clean"].loc[names].pred
            )
            raw = views["clean"][sl].cuda()
            raw_pred = clf(raw).argmax(1)
            np.testing.assert_array_equal(
                raw_pred.cpu().numpy(), originals.loc["clean"].loc[names].raw_pred
            )
            for v in ("pgd", "autoattack"):
                z = outputs[v][sl]
                guess = clf(z).argmax(1)
                np.testing.assert_array_equal(
                    guess.cpu().numpy(), prior.loc[v].loc[names].pred
                )
                for key, ref, target in (
                    ("paired", clean, correct),
                    ("source", raw, raw_pred),
                ):
                    for part, m in masks.items():
                        left = clf(torch.lerp(z, ref, m)).argmax(1)
                        right = clf(torch.lerp(ref, z, m)).argmax(1)
                        flags = (
                            torch.stack([correct, guess, left, right, target], 1)
                            == yy[:, None]
                        )
                        frames.append(
                            pd.DataFrame(
                                {
                                    "method": method,
                                    "reference": key,
                                    "part": part,
                                    "sample": names,
                                    "view": v,
                                    **dict(
                                        zip(
                                            ["clean", "base", "inner", "outer", "both"],
                                            flags.long().cpu().T.numpy(),
                                            strict=True,
                                        )
                                    ),
                                }
                            )
                        )
        print(method, round(time.monotonic() - start, 1), flush=True)
    df = pd.concat(frames, ignore_index=True)
    keys = ["method", "reference", "part", "sample", "view"]
    if df.duplicated(keys).any() or len(df) != len(ids) * len(methods) * len(masks) * 4:
        raise ValueError("Duplicate or missing repairs")
    df.to_csv(path / "pred.csv", index=False)
    # Include unchanged clean success in the joint metric only, with a separate clean row.
    clean = df[df.view == "pgd"].copy()
    clean["view"] = "clean"
    for col in ("base", "inner", "outer", "both"):
        clean[col] = clean.clean
    full = pd.concat([df, clean], ignore_index=True)
    angles = pd.read_csv(primary.parent / "azimuths.csv", index_col="sample")
    calculate(full, angles, path)
    record(
        path / "protocol.json",
        {
            "cfg": cfg,
            "primary": file_hash(primary / "protocol.json"),
            "images": file_hash(primary / f"images_{seed}/manifest.json"),
            "predictions": file_hash(path_pred),
            "methods": methods,
            "scope": "offline with clean references, never a deployable defense",
            "inner_weight": {n: float(w.mean()) for n, w in masks.items()},
        },
    )
    archive(path)


if __name__ == "__main__":
    main()
