"""Test cross-scale coherence gates using only the clean-response model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.models.classifier import load_classifier
from clean_curve_manifold import load_curves
from evaluate_clean_curve_predictor import CurveNet, features


def main():
    p = argparse.ArgumentParser(); p.add_argument("trace", type=Path); args = p.parse_args()
    trace = args.trace.resolve(); root = trace / "spatial/clean_curve_predictor"
    checkpoint = torch.load(root / "model.pt", weights_only=True)
    levels = checkpoint["levels"]; dev = torch.device("cuda")
    model = CurveNet(len(levels)).to(dev); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    mean, std = checkpoint["feature_mean"].to(dev), checkpoint["feature_std"].to(dev)
    tmean, tstd = checkpoint["target_mean"].to(dev), checkpoint["target_std"].to(dev)
    meta = json.loads((trace / "metadata.json").read_text(encoding="utf8")); cfg = meta["config"]; main_root = trace.parents[3]
    cfg["paths"]["base_classifier"] = str((main_root / cfg["paths"]["base_classifier"]).resolve())
    classifier, _ = load_classifier(cfg["paths"]["base_classifier"], dev, expected_classes=meta["classes"]); classifier.eval()
    rows = []
    for route in ("clean", "pgd", "autoattack"):
        q, ids, _ = load_curves(trace, "noise_scale_mechanism", "test", route); q = q.squeeze(2)
        xs, zs = [], []
        for mp in sorted((trace / "spatial/noise_scale_mechanism").glob("maps_*.pt")):
            start = int(mp.stem.split("_")[1]); pack = torch.load(trace / "spatial/trajectory_information" / f"test_{start:03d}.pt", weights_only=True)
            key = route if route != "pgd" else "pgd"; xs.append(pack["views"][key]["x"]); zs.append(pack["views"][key]["z"])
        x, endpoint = torch.cat(xs), torch.cat(zs).to(dev)
        with torch.no_grad(): pred = model((features(x).to(dev)-mean)/std).cpu()*tstd.cpu()+tmean.cpu()
        residual = q - pred
        # Clean-only scale normalization. These are target standard deviations,
        # estimated on clean training curves, not tuned on attacks.
        rn = residual / tstd.cpu().view(1, -1, 1, 1)
        signs = torch.sign(rn)
        coherence = torch.abs(signs.mean(1, keepdim=True))
        # A monotone scale profile is expected for a fixed input perturbation.
        profile = torch.tensor([0.22, 0.43, 0.64, 0.88, 1.0])[: len(levels)].view(1, -1, 1, 1)
        matched = (rn * profile).sum(1, keepdim=True) / profile.sum()
        methods = {
            "strongest": rn[:, -1:],
            "strongest_coherence": rn[:, -1:] * coherence,
            "matched_profile": matched,
            "matched_profile_coherence": matched * coherence,
            "mean_normalized": rn.mean(1, keepdim=True),
        }
        labels = torch.tensor([meta["classes"].index(s.split("/")[1]) for s in ids], device=dev)
        for method, residual_map in methods.items():
            for gain in (0.5, 1.0):
                gate = F.interpolate(residual_map.to(dev), size=(128,128), mode="bilinear", align_corners=False) * float(tstd[0, -1, 0, 0]) / 255
                cleaned = (endpoint - gain * gate).clamp(0,1)
                acc = (classifier(cleaned).argmax(1) == labels).float().mean()
                rows.append({"route": route, "method": method, "gain": gain, "accuracy": float(acc), "edit_rms": float(gate.flatten(1).square().mean(1).sqrt().mean()*255), "residual_mean": float(residual_map.abs().mean())})
    out = trace / "spatial/clean_curve_predictor"; path = out / "coherence_eval.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import pandas as pd; print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__": main()
