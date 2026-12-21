"""Test a mechanistic multi-noise-scale contrast, without classification metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.research.diffpure.bias_bands import radial_dct


def project(x: torch.Tensor) -> torch.Tensor:
    return radial_dct(F.avg_pool2d(x, 4), high=1 / 8)


def collect(trace: Path, tag: str, split: str, attack_key: str):
    out = trace / "spatial" / tag
    qs, ds, ids = [], [], []
    for mp in sorted(out.glob("maps_*.pt")):
        start = int(mp.stem.split("_")[1])
        pack = torch.load(mp, weights_only=True)
        src = torch.load(
            trace / "spatial/trajectory_information" / f"{split}_{start:03d}.pt",
            weights_only=True,
        )
        levels = pack["levels"]
        q0 = torch.stack([pack["responses"]["clean"][t] for t in levels], 1)
        response_key = "pgd20" if split == "test" and attack_key == "pgd" else attack_key
        q1 = torch.stack([pack["responses"][response_key][t] for t in levels], 1)
        x = src["views"]["clean"]["x"]
        adv = src["views"]["pgd" if split == "test" else "pgd10"]["x"]
        d = project((adv - x) * 255)
        qs.append(q0)
        ds.append(q1 - q0)
        ids.extend(pack["ids"])
    return torch.cat(qs), torch.cat(ds), ids


def norm_weights(w):
    w = w / w.norm().clamp_min(1e-12)
    return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--tag", default="noise_scale_mechanism")
    p.add_argument("--train-tag", default="noise_scale_train")
    p.add_argument("--val-tag", default="noise_scale_val")
    args = p.parse_args()
    trace = args.trace.resolve()
    qtrain, dtrain, train_ids = collect(trace, args.train_tag, "train", "pgd10")
    qval, dval, val_ids = collect(trace, args.val_tag, "val", "pgd10")
    levels = torch.load(
        next((trace / "spatial" / args.train_tag).glob("maps_*.pt")), weights_only=True
    )["levels"]
    # Mean spatial Gram matrices. Derive weights only from old-classifier PGD-10
    # training pairs. Validation is retained as a transfer check, not used to fit.
    def gram(x):
        z = x.double().flatten(2)
        return torch.einsum("nlt,nmt->lm", z, z) / (len(z) * z.shape[-1])

    g_clean, g_attack = gram(qtrain), gram(dtrain)
    eye = torch.eye(len(levels), dtype=torch.float64)
    ridge = g_clean.trace() / len(levels) * 1e-4
    eig, basis = torch.linalg.eigh(g_clean + ridge * eye)
    invsqrt = basis @ torch.diag(eig.clamp_min(1e-12).rsqrt()) @ basis.T
    whitened = invsqrt @ g_attack @ invsqrt
    _, vec = torch.linalg.eigh(whitened)
    w = norm_weights(invsqrt @ vec[:, -1]).float()
    single = torch.zeros_like(w)
    single[-1] = 1
    # A transparent two-scale control cancels the average clean projection at
    # the largest level using only training clean responses.
    denom = (qtrain[:, 0].double() * qtrain[:, 0].double()).sum().clamp_min(1e-12)
    c = (qtrain[:, 0].double() * qtrain[:, -1].double()).sum() / denom
    two = torch.zeros_like(w)
    two[0], two[-1] = -float(c), 1.0
    two = norm_weights(two)
    methods = {"single_strongest": single, "two_level_clean_cancel": two, "learned_max_ratio": w}

    def evaluate(split, tag, attack_key):
        qc, da, ids = collect(trace, tag, split, attack_key)
        src_rows = []
        source_dir = trace / "spatial/trajectory_information"
        delta_by_id = {}
        for mp in sorted((trace / "spatial" / tag).glob("maps_*.pt")):
            start = int(mp.stem.split("_")[1])
            src = torch.load(source_dir / f"{split}_{start:03d}.pt", weights_only=True)
            x = src["views"]["clean"]["x"]
            adv_name = "pgd" if split == "test" else "pgd10"
            d = project((src["views"][adv_name]["x"] - x) * 255)
            delta_by_id.update({sid: d[i] for i, sid in enumerate(src["ids"])})
        for method, weight in methods.items():
            normal = torch.einsum("l,nlchw->nchw", weight, qc)
            attack = torch.einsum("l,nlchw->nchw", weight, da)
            for i, sid in enumerate(ids):
                delta = delta_by_id[sid]
                a, b = attack[i].flatten().double(), delta.flatten().double()
                cos = F.cosine_similarity(a[None], b[None], dim=1, eps=1e-12)[0]
                src_rows.append(
                    {
                        "split": split,
                        "attack": attack_key,
                        "method": method,
                        "sample": sid,
                        "clean_rms": float(normal[i].double().square().mean().sqrt()),
                        "attack_signal_rms": float(attack[i].double().square().mean().sqrt()),
                        "direction_cosine": float(cos),
                        "projection": float((a * b).sum() / b.square().sum().clamp_min(1e-12)),
                    }
                )
        return src_rows

    rows = []
    rows.extend(evaluate("train", args.train_tag, "pgd10"))
    rows.extend(evaluate("val", args.val_tag, "pgd10"))
    for attack in ("pgd", "autoattack"):
        rows.extend(evaluate("test", args.tag, attack))

    out = trace / "spatial" / args.tag
    with (out / "contrast_per_image.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {
        "train_ids_sha256": __import__("hashlib").sha256("\n".join(train_ids).encode()).hexdigest(),
        "val_ids_sha256": __import__("hashlib").sha256("\n".join(val_ids).encode()).hexdigest(),
        "fit_split": "320 paired old-classifier PGD-10 training images only",
        "levels": levels,
        "ridge_fraction": 1e-4,
        "weights": {key: value.tolist() for key, value in methods.items()},
        "train_clean_gram": g_clean.tolist(),
        "train_attack_gram": g_attack.tolist(),
        "interpretation": "An offline oracle diagnostic: clean response and attack response are separated using paired clean/attacked runs. It is not an inference-time purifier.",
    }
    (out / "contrast_protocol.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    import pandas as pd
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["split", "attack", "method"]).agg(
        n=("sample", "nunique"), clean_rms=("clean_rms", "mean"),
        attack_signal_rms=("attack_signal_rms", "mean"), direction_cosine=("direction_cosine", "mean"),
        projection=("projection", "mean"),
    ).reset_index()
    summary.to_csv(out / "contrast_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("weights", settings["weights"])


if __name__ == "__main__":
    main()
