"""Measure contrast coverage of a centered native-grid crop; no classification."""

import argparse
import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest
from advpur.research.diffpure.bias import box


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    root = ROOT / args.trace
    cfg = json.loads((root / "metadata.json").read_text(encoding="utf8"))["config"]
    data = make_dataset(cfg, "test")
    manifest = source_manifest(data)
    assert manifest["gray_representation"] == "sqrt_amplitude"
    clip = manifest["display_clip_amplitude"][1]
    raw = Path(manifest["raw_root"])
    source = ROOT / cfg["paths"]["advdetect"] / "src/advdetect/datasets/phoenix.py"
    spec = spec_from_file_location("_coverage_phoenix", source)
    decoder = module_from_spec(spec)
    spec.loader.exec_module(decoder)
    torch.set_num_threads(3)
    rows = []
    for record in data.records:
        path = raw / record["source"]
        header, height, width, _ = decoder.read_header(path)
        amplitude = decoder.read_display_amplitude(path)
        grid = np.sqrt(np.clip(amplitude / clip, 0, 1))
        image = torch.from_numpy(grid)[None, None]
        response = (box(image, 5) - box(image, 17)).squeeze().numpy()
        top = max(0, (response.shape[0] - 128) // 2)
        left = max(0, (response.shape[1] - 128) // 2)
        keep = np.zeros(response.shape, dtype=bool)
        keep[top : top + 128, left : left + 128] = True
        values = dict(
            sample=record["output"],
            class_name=record["class"],
            rows=height,
            cols=width,
            range_m=float(header["RangePixelSpacing"]),
            cross_range_m=float(header["CrossRangePixelSpacing"]),
        )
        for name, s in (("bright", 1), ("dark", -1)):
            score = np.maximum(s * response, 0)
            count = max(1, round(0.01 * score.size))
            indices = np.argpartition(score.ravel(), -count)[-count:]
            values[name + "_top_fraction"] = float(keep.ravel()[indices].mean())
            values[name + "_energy_fraction"] = float(
                np.sum(score[keep] ** 2) / max(np.sum(score**2), 1e-12)
            )
        rows.append(values)
    with (root / "spatial" / "native_crop_coverage.csv").open(
        "w", encoding="utf8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
