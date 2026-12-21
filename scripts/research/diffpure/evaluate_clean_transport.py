"""Evaluate clean-only predicted transport as a correction to stored DiffPure."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.models.classifier import load_classifier
from clean_curve_manifold import load_curves
from train_clean_transport import TransportNet, features


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model-dir", default="clean_transport")
    args = parser.parse_args()
    trace = args.trace.resolve()
    root = trace / "spatial" / args.model_dir
    ck = torch.load(root / "model.pt", weights_only=True)
    dev = torch.device("cuda")
    net = TransportNet(ck["in_channels"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    mean, std = ck["mean"].to(dev), ck["std"].to(dev)
    meta = json.loads((trace / "metadata.json").read_text(encoding="utf8"))
    main_root = trace.parents[3]
    cfg = meta["config"]
    cfg["paths"]["base_classifier"] = str((main_root / cfg["paths"]["base_classifier"]).resolve())
    clf, _ = load_classifier(cfg["paths"]["base_classifier"], dev, expected_classes=meta["classes"])
    clf.eval()
    rows = []
    for route in ("clean", "pgd", "autoattack"):
        q, ids, _ = load_curves(trace, "noise_scale_mechanism", "test", route)
        q = q.squeeze(2)
        xs, zs = [], []
        for mp in sorted((trace / "spatial/noise_scale_mechanism").glob("maps_*.pt")):
            start = int(mp.stem.split("_")[1])
            pack = torch.load(
                trace / "spatial/trajectory_information" / f"test_{start:03d}.pt",
                weights_only=True,
            )
            xs.append(pack["views"][route]["x"])
            zs.append(pack["views"][route]["z"])
        x, z = torch.cat(xs), torch.cat(zs)
        inp = torch.cat((features(x), q), 1)[:, : ck["in_channels"]]
        pred = net((inp.to(dev) - mean) / std).cpu()
        labels = torch.tensor([meta["classes"].index(s.split("/")[1]) for s in ids], device=dev)
        x, z = x.to(dev), z.to(dev)
        base = (clf(z).argmax(1) == labels).float().mean()
        raw = (clf(x).argmax(1) == labels).float().mean()
        correction = F.interpolate(pred.to(dev), size=(128, 128), mode="bilinear", align_corners=False)
        for gain in (0.25, 0.5, 0.75, 1.0, 1.25):
            for sign in (-1.0, 1.0):
                cleaned = (z + sign * gain * correction).clamp(0, 1)
                acc = (clf(cleaned).argmax(1) == labels).float().mean()
                edit = (cleaned - z).flatten(1).square().mean(1).sqrt().mean() * 255
                rows.append({
                    "route": route, "gain": gain, "sign": sign,
                    "raw_accuracy": float(raw), "diffpure_accuracy": float(base),
                    "corrected_accuracy": float(acc), "correction_rms": float(edit), "n": len(ids),
                })
    out = trace / "spatial" / args.model_dir
    with (out / "evaluation.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
