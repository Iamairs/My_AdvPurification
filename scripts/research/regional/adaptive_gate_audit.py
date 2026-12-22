"""Observe gate response to fixed caches and benign display perturbations, no tuning."""

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import setup
from study import record
from train import config
from train_texture import load_texture

from advpur.common.artifacts import file_hash


def benign(x):
    rng = torch.Generator().manual_seed(9753)
    uniform = torch.rand(x.shape, generator=rng).sub(0.5)
    white = torch.randn(x.shape, generator=rng)
    return {
        "clean_dither": (x + uniform / 255).clamp(0, 1),
        "clean_gain": x * 0.90,
        "clean_contrast": (x * 1.06 - 0.02).clamp(0, 1),
        "clean_gamma_0.9": x.pow(0.9),
        "clean_gamma_1.1": x.pow(1.1),
        "clean_gaussian_2": (x + white * (2 / 255)).clamp(0, 1),
        "clean_gaussian_4": (x + white * (4 / 255)).clamp(0, 1),
        "clean_bicubic": torch.nn.functional.interpolate(
            torch.nn.functional.interpolate(
                x, (120, 120), mode="bicubic", align_corners=False, antialias=True
            ),
            (128, 128),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0, 1),
    }


def auc(positive, negative):
    # Rank statistic with equally weighted ties and independent draws from the two sets.
    n = len(negative)
    m = len(positive)
    joined = pd.concat([negative, positive], ignore_index=True)
    rank = joined.rank(method="average").iloc[n:].sum()
    return float((rank - m * (m + 1) / 2) / (m * n))


def summarize(df):
    rows = []
    for seed, part in df.groupby("model"):
        clean = part[part.view == "clean"].set_index("sample").gate
        for name, group in part.groupby("view"):
            values = group.set_index("sample").gate
            paired = clean.loc[values.index]
            rows.append(
                {
                    "model": seed,
                    "view": name,
                    "n": len(group),
                    "mean": values.mean(),
                    "above_0.5": (values > 0.5).mean(),
                    "q05": values.quantile(0.05),
                    "q50": values.median(),
                    "q95": values.quantile(0.95),
                    "auc_vs_clean": auc(values, clean),
                    "higher_than_clean_same_id": (values > paired).mean(),
                    "mean_time_low_1": 1 + 149 * values.mean(),
                    "mean_time_low_90": 90 + 60 * values.mean(),
                    "raw_accuracy": group.correct.mean(),
                    "rms_255": group.rms_255.mean(),
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    a, root = setup(cfg)
    dst = root / "gate_audit"
    dst.mkdir(exist_ok=True)
    clf, views, y, ids, meta = inputs(cfg, "primary")
    _, extra, ey, eids, emeta = inputs(cfg, "extended")
    if ids != eids or not y.equal(ey) or meta["classifier"] != emeta["classifier"]:
        raise ValueError("Changed cohort")
    x = views["clean"]
    views.update(extra)
    views.update(benign(x))
    views["pgd_rounded"] = (views["pgd"] * 255).round() / 255
    views["aa_rounded"] = (views["autoattack"] * 255).round() / 255
    seeds = cfg["texture"]["seeds"]
    models = {s: load_texture(cfg, s) for s in seeds}
    lock = read(root / "selection.json")
    if lock["model_hashes"]["texture"] != models[seeds[0]][1]:
        raise ValueError("Unrecognized gate")
    meta.update(
        views=list(views),
        models={k: v[1] for k, v in models.items()},
        ids=ids,
        seeds=seeds,
        benign_seed=9753,
        batch=a["batch"],
        extended=emeta["supplementary"],
        scope="post hoc diagnostics only",
    )
    record(dst / "protocol.json", meta)
    rows = []
    for name, tensor in views.items():
        for i in range(0, len(y), a["batch"]):
            sl = slice(i, i + a["batch"])
            obs = tensor[sl].cuda()
            rms = 255 * (obs - x[sl].cuda()).square().mean((1, 2, 3)).sqrt()
            logits = clf(obs)
            correct = logits.argmax(1) == y[sl].cuda()
            for seed, (net, _) in models.items():
                value = net(obs)[0].sigmoid().flatten()
                for sid, (score, ok, delta) in zip(
                    ids[sl], torch.stack([value, correct, rms], 1).tolist(), strict=True
                ):
                    rows.append([seed, name, sid, score, int(ok), delta])
        print("checked", name, flush=True)
    df = pd.DataFrame(
        rows, columns=["model", "view", "sample", "gate", "correct", "rms_255"]
    )
    if (
        len(df) != len(ids) * len(views) * len(seeds)
        or df.duplicated(["model", "view", "sample"]).any()
        or not np.isfinite(df.gate).all()
        or not df.gate.between(0, 1).all()
    ):
        raise ValueError("Invalid observations")
    anchor = pd.read_csv(root / "primary" / f"pred_{a['test_seeds'][0]}.csv")
    anchor = anchor[anchor.method == "uniform"].set_index(["view", "sample"])
    base = df[df.model == seeds[0]].set_index(["view", "sample"])
    if (anchor.gate - base.loc[anchor.index].gate).abs().max() > 1e-6:
        raise ValueError("Different decisions from the frozen policy")
    table = summarize(df)
    df.to_csv(dst / "values.csv", index=False)
    table.to_csv(dst / "summary.csv", index=False)
    table.groupby("view")[["mean", "above_0.5", "auc_vs_clean"]].agg(
        ["min", "max"]
    ).to_csv(dst / "seed_range.csv")
    print(
        table[table.model == seeds[0]][
            ["view", "mean", "above_0.5", "auc_vs_clean", "raw_accuracy", "rms_255"]
        ]
        .round(4)
        .to_string(index=False)
    )
    files = sorted(dst.glob("*.csv")) + [dst / "protocol.json"]
    (dst / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
