"""Fit clean MSTAR chips and export aligned point-center maps for DiffPure."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from advpur.common.artifacts import file_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset
from advpur.methods.diffpure.asc_supervision import LABEL_FORMAT
from asc_extraction.display_alignment import to_display_xy
from asc_extraction.fit import extract
from asc_extraction.model import Geometry, ResponseModel
from asc_extraction.phoenix import read_phoenix
from asc_extraction.recognition import png_centers, read_gray


def rasterize(xy, size, sigma):
    axis = np.arange(size, dtype=np.float32)
    dx = axis[None, None, :] - xy[:, 0, None, None]
    dy = axis[None, :, None] - xy[:, 1, None, None]
    return np.exp(-(dx**2 + dy**2) / (2 * sigma**2)).max(axis=0, keepdims=True).astype(np.float32)


def export_one(record, dataset_root, raw_root, out, recipe):
    metadata = {}
    if recipe["method"] == "png_peaks":
        source = dataset_root / record["output"]
        points = png_centers(read_gray(source))[:, :2]
    else:
        source = (raw_root / record["source"]).resolve()
        if not source.is_relative_to(raw_root) or file_hash(source) != record["source_sha256"]:
            raise ValueError(f"Raw chip differs from the conversion manifest: {source}")
        chip = read_phoenix(source)
        image = chip.image
        if image.shape != (record["rows"], record["cols"]):
            raise ValueError(f"Unexpected Phoenix geometry: {source}")
        response = ResponseModel(Geometry.from_mstar(image.shape, chip.header))
        with threadpool_limits(limits=1, user_api="blas"):
            fit = extract(image, response, method=recipe["method"], count=recipe["count"],
                          sweeps=recipe["sweeps"], estimate_alpha=False)
        points = to_display_xy(fit.parameters[:, :2], image.shape, recipe["size"])
        metadata = {"image_nmse": float(fit.image_nmse), "failed_searches": int(fit.failed_searches)}
    if len(points) != recipe["count"] or not np.isfinite(points).all():
        raise ValueError(f"Invalid number or coordinates of fitted centers: {source}")
    relative = Path(record["output"]).with_suffix(".npy")
    path = out / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.npy")
    np.save(pending, rasterize(points, recipe["size"], recipe["sigma_px"]), allow_pickle=False)
    pending.replace(path)
    return {"sample_id": record["output"], "split": record["model_split"],
            "output": relative.as_posix(), "sha256": file_hash(path),
            "source_sha256": record["source_sha256"], **metadata}


def main():
    parser = argparse.ArgumentParser(description="从干净的 MSTAR 复数原片生成 DiffPure 训练用散射点热图")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--raw-root", help="原始 Phoenix 数据的根目录。默认使用转换清单中的 raw_root")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sigma", type=float, default=1.5)
    parser.add_argument("--source", choices=["relax", "png_peaks"], default="relax")
    args = parser.parse_args()
    if args.workers < 1 or not math.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("workers and sigma must be positive")
    config = load_config(args.config, args.overrides)
    if config["method"] != "diffpure" or config["dataset"]["name"] != "mstar_soc":
        parser.error("Expected a DiffPure MSTAR config")
    if config["profile"] not in {"smoke", "benchmark"}:
        parser.error("Expected profile=benchmark or profile=smoke")
    train, val = (make_dataset(config, split) for split in ("train", "val"))
    if config["profile"] != "smoke" and any(len(ds) != ds.full_count for ds in (train, val)):
        parser.error("Use profile=smoke when exporting a subset")
    conversion = json.loads(train.manifest_path.read_text(encoding="utf-8"))
    if conversion["decoder_layout"] != "native_C_rows_cols_then_transpose" or train.expected_size != 128:
        parser.error("Expected V3 native axis mapping and a 128x128 display image")
    raw = resolve_path(args.raw_root or conversion["raw_root"]).resolve() if args.source == "relax" else None
    out = resolve_path(args.out).resolve()
    if raw is not None and not raw.is_dir():
        parser.error(f"MSTAR raw root does not exist: {raw}")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        parser.error(f"Output already has a completed manifest. Choose another output: {out}")
    recipe = {"method": args.source, "count": 24, "size": 128, "sigma_px": args.sigma,
              "composition": "maximum_of_unweighted_gaussians", "coordinates": "V3_display_xy"}
    if args.source == "relax":
        recipe.update(model="point", alpha=0, sweeps=5, raw_root=str(raw),
                      extractor_sha256={name: file_hash(ROOT / "asc_extraction" / name)
                                        for name in ("phoenix.py", "model.py", "fit.py", "sparse.py", "display_alignment.py")})
    else:
        recipe.update(peak_suppression_radius_px=3,
                      extractor_sha256={"recognition.py": file_hash(ROOT / "asc_extraction/recognition.py")})
    records = train.records + val.records
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        exported = []
        for entry in pool.map(export_one, records, repeat(train.root), repeat(raw), repeat(out), repeat(recipe)):
            exported.append(entry)
            if len(exported) % 100 == 0 or len(exported) == len(records):
                print(f"{len(exported)}/{len(records)}", flush=True)
    manifest = {"format": LABEL_FORMAT, "role": "clean_asc", "profile": config["profile"],
                "source_manifest_sha256": train.manifest_sha256, "recipe": recipe, "records": exported}
    pending = manifest_path.with_suffix(".pending")
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(manifest_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
