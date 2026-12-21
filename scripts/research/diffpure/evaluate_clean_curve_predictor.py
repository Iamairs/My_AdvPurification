"""Evaluate clean-only response prediction and residual geometry."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from train_clean_curve_predictor import CurveNet, features
from clean_curve_manifold import load_curves


def auc(clean: torch.Tensor, attack: torch.Tensor) -> float:
    order = torch.argsort(torch.cat((clean, attack)))
    labels = torch.cat((torch.zeros_like(clean), torch.ones_like(attack)))[order]
    ranks = torch.arange(1, len(labels) + 1, dtype=torch.float64)
    return float((ranks * labels).sum() - len(attack) * (len(attack) + 1) / 2) / (len(clean) * len(attack))


def main():
    p = argparse.ArgumentParser(); p.add_argument("trace", type=Path); args = p.parse_args()
    trace = args.trace.resolve(); root = trace / "spatial/clean_curve_predictor"
    checkpoint = torch.load(root / "model.pt", weights_only=True)
    levels = checkpoint["levels"]
    dev = torch.device("cuda")
    model = CurveNet(len(levels)).to(dev); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    mean, std = checkpoint["feature_mean"].to(dev), checkpoint["feature_std"].to(dev)
    tmean, tstd = checkpoint["target_mean"].to(dev), checkpoint["target_std"].to(dev)
    rows = []
    for split, tag, routes in (("train", "noise_scale_train", ("clean", "pgd10")), ("val", "noise_scale_val", ("clean", "pgd10")), ("test", "noise_scale_mechanism", ("clean", "pgd", "autoattack"))):
        q_clean, clean_ids, _ = load_curves(trace, tag, split, "clean")
        q_clean = q_clean.squeeze(2)
        scores = {}
        for route in routes:
            q, ids, delta = load_curves(trace, tag, split, route)
            q = q.squeeze(2)
            source = []
            for mp in sorted((trace / "spatial" / tag).glob("maps_*.pt")):
                start = int(mp.stem.split("_")[1])
                pack = torch.load(trace / "spatial/trajectory_information" / f"{split}_{start:03d}.pt", weights_only=True)
                source.append(pack["views"][route]["x"])
            x = torch.cat(source)
            with torch.no_grad():
                pred = model((features(x).to(dev) - mean) / std).cpu() * tstd.cpu() + tmean.cpu()
            # Prediction is a normal response curve for the observed input.
            residual = q - pred
            score = residual.flatten(1).double().square().mean(1).sqrt()
            scores[route] = score
            for i, sid in enumerate(ids):
                for j, level in enumerate(levels):
                    rr = residual[i, j].flatten().double()
                    row = {"split": split, "route": route, "sample": sid, "level": level, "normal_prediction_error": float((pred[i,j] - q_clean[i,j]).double().square().mean().sqrt()), "residual_rms": float(rr.square().mean().sqrt())}
                    if route != "clean":
                        dd = delta[i].flatten().double()
                        true_attack = (q[i, j] - q_clean[i, j]).flatten().double()
                        row["direction_cosine"] = float(F.cosine_similarity(rr[None], dd[None], dim=1)[0])
                        row["projection"] = float((rr * dd).sum() / dd.square().sum().clamp_min(1e-12))
                        row["paired_signal_cosine"] = float(F.cosine_similarity(rr[None], true_attack[None], dim=1)[0])
                    rows.append(row)
        if split == "test":
            for route in ("pgd", "autoattack"):
                rows.append({"split": split, "route": route, "level": "all", "auc_residual_score": auc(scores["clean"], scores[route]), "clean_score": float(scores["clean"].mean()), "attack_score": float(scores[route].mean())})
    out = trace / "spatial/clean_curve_predictor"
    with (out / "evaluation_per_image.csv").open("w", encoding="utf8", newline="") as f:
        fields = sorted({k for row in rows for k in row}); writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    import pandas as pd
    frame = pd.DataFrame(rows)
    summary = frame[frame.level != "all"].groupby(["split", "route", "level"]).mean(numeric_only=True).reset_index()
    summary.to_csv(out / "evaluation_summary.csv", index=False)
    print(summary.to_string(index=False)); print(frame[frame.level == "all"].to_string(index=False))


if __name__ == "__main__": main()
