"""Verify raw chips and pixel coordinates against the existing MSTAR V3 images."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .__main__ import output_path, project_path, write_json
from .phoenix import read_phoenix


def to_display_xy(xy: np.ndarray, native_shape: tuple[int, int], size: int) -> np.ndarray:
    """Map native zero-based x,y pixel centers into the square V3 image."""
    return (np.asarray(xy)[..., ::-1] + .5) * (size / np.asarray(native_shape)) - .5


def verify(raw_root: Path, display_root: Path) -> dict:
    manifest = json.loads((display_root / "conversion_manifest.json").read_text(encoding="utf-8"))
    low, high = manifest["display_bounds"]
    if (manifest["decoder_layout"] != "native_C_rows_cols_then_transpose"
            or manifest["gray_representation"] != "sqrt_amplitude"
            or manifest["resize"] != "Pillow LANCZOS square resize" or low != 0 or high <= 0):
        raise ValueError("Unexpected pixel transform for the frozen MSTAR V3 manifest")
    size = int(manifest["image_size"])
    counts = Counter()
    failures = []
    for record in manifest["records"]:
        source = raw_root / record["source"]
        target = display_root / record["output"]
        checks = []
        if not source.is_file() or not target.is_file():
            failures.append({"source": record["source"], "failed": ["missing_file"]})
            continue
        counts["pairs_present"] += 1
        if hashlib.sha256(source.read_bytes()).hexdigest() == record["source_sha256"]:
            counts["same_raw_bytes"] += 1
        else:
            checks.append("raw_sha256")
        if hashlib.sha256(target.read_bytes()).hexdigest() == record["png_sha256"]:
            counts["same_png_bytes"] += 1
        else:
            checks.append("png_sha256")
        magnitude = np.ascontiguousarray(read_phoenix(source).magnitude.T)
        values = np.rint(255 * np.sqrt(np.clip(magnitude / high, 0, 1))).astype(np.uint8)
        image = Image.fromarray(values)
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        with Image.open(target) as stored:
            if np.array_equal(np.asarray(image), np.asarray(stored)):
                counts["same_recomputed_pixels"] += 1
            else:
                checks.append("display_pixels")
        if checks:
            failures.append({"source": record["source"], "failed": checks})
    return {"dataset_version": manifest["dataset_version"], "expected_pairs": len(manifest["records"]),
            "counts": dict(counts), "image_size": size, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("display_root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(project_path(args.raw_root), project_path(args.display_root))
    destination = output_path(args.out, "display_alignment")
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "summary.json", result)
    print(f"{destination}: {result['counts']}")
    if result["failures"]:
        raise SystemExit(f"{len(result['failures'])} entries failed; see summary.json")


if __name__ == "__main__":
    main()
