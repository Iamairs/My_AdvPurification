"""Summarize paired response geometry across diffusion noise levels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.research.diffpure.bias_bands import radial_dct


def project(value: torch.Tensor) -> torch.Tensor:
    return radial_dct(F.avg_pool2d(value, 4), high=1 / 8)
def rms(value: torch.Tensor) -> float:
    return float(value.double().square().mean().sqrt())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float(F.cosine_similarity(a[None], b[None], eps=1e-12)[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--tag", default="noise_scale_mechanism")
    args = p.parse_args()
    trace = args.trace.resolve()
    out = trace / "spatial" / args.tag
    groups: list[dict] = []
    per_image: list[dict] = []
    for maps_path in sorted(out.glob("maps_*.pt")):
        pack = torch.load(maps_path, weights_only=True)
        start = int(maps_path.stem.split("_")[1])
        source = torch.load(
            trace / "spatial/trajectory_information" / f"test_{start:03d}.pt",
            weights_only=True,
        )
        views = source["views"]
        levels = pack["levels"]
        for index, sample in enumerate(pack["ids"]):
            clean_base = views["clean"]["x"][index : index + 1]
            for attack, key in (("pgd20", "pgd"), ("autoattack", "autoattack")):
                delta = project((views[key]["x"][index : index + 1] - clean_base) * 255)
                qclean = {t: pack["responses"]["clean"][t][index : index + 1] for t in levels}
                qattack = {t: pack["responses"][attack][t][index : index + 1] for t in levels}
                qdiff = {t: qattack[t] - qclean[t] for t in levels}
                reference = levels[-1]
                for t in levels:
                    v = qdiff[t].flatten().double()
                    d = delta.flatten().double()
                    dd = d.square().sum().clamp_min(1e-12)
                    coefficient = float((v * d).sum() / dd)
                    residual = v - d * coefficient
                    base_v = qclean[t]
                    per_image.append(
                        {
                            "sample": sample,
                            "class": sample.split("/")[1],
                            "attack": attack,
                            "level": t,
                            "clean_rms": rms(base_v),
                            "paired_rms": rms(qdiff[t]),
                            "input_delta_rms": rms(delta),
                            "projection_on_delta": coefficient,
                            "direction_cosine": cosine(qdiff[t], delta),
                            "orthogonal_ratio": float(residual.norm() / v.norm().clamp_min(1e-12)),
                            "paired_cosine_to_max_level": cosine(qdiff[t], qdiff[reference]),
                            "clean_cosine_to_max_level": cosine(base_v, qclean[reference]),
                        }
                    )

    if not per_image:
        raise RuntimeError(f"No response maps under {out}")
    fields = list(per_image[0])
    with (out / "geometry_per_image.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_image)

    # Class-stratified bootstrap by image, preserving paired comparisons.
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(per_image)
    summary = []
    for (attack, level), subset in frame.groupby(["attack", "level"], sort=True):
        row = {"attack": attack, "level": int(level), "n": int(subset["sample"].nunique())}
        for column in fields[5:]:
            vals = subset[column].to_numpy(float)
            row[f"{column}_mean"] = float(vals.mean())
            row[f"{column}_median"] = float(np.median(vals))
        summary.append(row)
    summary_fields = list(summary[0])
    with (out / "geometry_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)

    # Ratios and paired-direction consistency, reported as descriptive statistics.
    descriptive = {
        "n_images": int(frame["sample"].nunique()),
        "levels": levels,
        "note": "Means are over the same images. No independent noise-seed replication was performed in this follow-up.",
        "tables": summary,
    }
    (out / "geometry_summary.json").write_text(
        json.dumps(descriptive, indent=2), encoding="utf-8"
    )
    print((out / "geometry_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
