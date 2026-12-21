"""Evaluate a conservative clean-only curve residual gate on stored DDIM outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.models.classifier import load_classifier
from evaluate_clean_curve_predictor import CurveNet, features
from clean_curve_manifold import load_curves


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument("trace", type=Path); p.add_argument("--model-dir", default="clean_curve_predictor"); args = p.parse_args()
    trace = args.trace.resolve(); root = trace / "spatial" / args.model_dir
    checkpoint = torch.load(root / "model.pt", weights_only=True)
    levels = checkpoint["levels"]
    dev = torch.device("cuda")
    model = CurveNet(len(levels)).to(dev); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    mean, std = checkpoint["feature_mean"].to(dev), checkpoint["feature_std"].to(dev)
    tmean, tstd = checkpoint["target_mean"].to(dev), checkpoint["target_std"].to(dev)
    meta = json.loads((trace / "metadata.json").read_text(encoding="utf8")); cfg = meta["config"]
    main_root = trace.parents[3]
    cfg["paths"]["base_classifier"] = str((main_root / cfg["paths"]["base_classifier"]).resolve())
    classifier, _ = load_classifier(cfg["paths"]["base_classifier"], dev, expected_classes=meta["classes"])
    classifier.eval()
    rows = []
    for route in ("clean", "pgd", "autoattack"):
        q, ids, _ = load_curves(trace, "noise_scale_mechanism", "test", route); q = q.squeeze(2)
        source = []
        for mp in sorted((trace / "spatial/noise_scale_mechanism").glob("maps_*.pt")):
            start = int(mp.stem.split("_")[1]); pack = torch.load(trace / "spatial/trajectory_information" / f"test_{start:03d}.pt", weights_only=True)
            source.append(pack["views"][route if route != "pgd" else "pgd"]["x"])
        x = torch.cat(source)
        pred = model((features(x).to(dev) - mean) / std).cpu() * tstd.cpu() + tmean.cpu()
        residual = q - pred
        # Stored output is the native DDIM endpoint, so this is only a result
        # check for the conservative gate, not a replacement for the sampler.
        z = []
        for mp in sorted((trace / "spatial/trajectory_information").glob("test_*.pt")):
            pack = torch.load(mp, weights_only=True); z.append(pack["views"][route if route != "pgd" else "pgd"]["z"])
        z = torch.cat(z)
        image = x.to(dev); endpoint = z.to(dev)
        labels = torch.tensor([meta["classes"].index(s.split("/")[1]) for s in ids], device=dev)
        for level_i, level in enumerate(levels):
            gate = F.interpolate(residual[:, level_i, None].to(dev), size=(128,128), mode="bilinear", align_corners=False) / 255
            for gain in (0.0, 0.25, 0.5, 1.0):
                cleaned = (endpoint - gain * gate).clamp(0,1)
                logits = classifier(cleaned)
                correct = (logits.argmax(1) == labels).float()
                edit = (cleaned - endpoint).flatten(1).square().mean(1).sqrt() * 255
                rows.append({"route": route, "level": level, "gain": gain, "accuracy": float(correct.mean()), "edit_rms": float(edit.mean()), "n": len(ids)})
    out = root
    with (out / "gate_eval.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__": main()
