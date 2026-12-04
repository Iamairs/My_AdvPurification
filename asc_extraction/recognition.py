"""Measure the recognition value of scattering centers on matched MSTAR V3 splits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .__main__ import project_path, write_json
from .display_alignment import to_display_xy
from .fit import extract
from .model import Geometry, ResponseModel
from .phoenix import read_phoenix


METHODS = ("png_peaks", "relax", "fista_relax")
COUNT = 24


@dataclass(frozen=True)
class Sample:
    raw: str
    png: str
    label: str
    split: str
    raw_digest: str
    png_digest: str


def read_v3(display: Path):
    manifest = display / "conversion_manifest.json"
    payload = manifest.read_bytes()
    contents = json.loads(payload.decode("utf-8"))
    if (contents["image_size"] != 128 or contents["gray_representation"] != "sqrt_amplitude"
            or contents["decoder_layout"] != "native_C_rows_cols_then_transpose"):
        raise ValueError("Unexpected image format for this MSTAR V3 experiment")
    return contents, hashlib.sha256(payload).hexdigest()


def draw_samples(manifest: dict, counts: dict[str, int], seed: int) -> list[Sample]:
    rng = np.random.default_rng(seed)
    groups = {}
    for record in manifest["records"]:
        split = record["model_split"]
        sample = Sample(record["source"], record["output"], record["class"], split,
                        record["source_sha256"], record["png_sha256"])
        groups.setdefault((split, record["class"]), []).append(sample)
    selected = []
    for split in ("train", "val", "test"):
        for label in manifest["class_names"]:
            samples = sorted(groups[split, label], key=lambda s: s.raw)
            selected.extend(samples[i] for i in sorted(rng.choice(len(samples), counts[split], replace=False)))
    # Sample-level disjointness by provenance, independent of display paths.
    if len({sample.raw_digest for sample in selected}) != len(selected):
        raise ValueError("Duplicate raw image contents in the selected splits")
    return selected


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255


def png_centers(gray: np.ndarray) -> np.ndarray:
    strength = gray.copy()
    yy, xx = np.indices(gray.shape)
    centers = []
    for _ in range(COUNT):
        y, x = np.unravel_index(strength.argmax(), strength.shape)
        centers.append((x, y, gray[y, x]))
        strength[(xx - x) ** 2 + (yy - y) ** 2 <= 9] = -1
    return np.asarray(centers)


def _extract_sample(job):
    sample, root, display, directory = job
    path = directory / sample.split / sample.label / (Path(sample.png).stem + ".npz")
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = root / sample.raw
    image_path = display / sample.png
    for source, expected in ((raw_path, sample.raw_digest), (image_path, sample.png_digest)):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input identity differs from the V3 manifest: {source}")
    gray = read_gray(image_path)
    centers = {"png_peaks": png_centers(gray)}
    chip = read_phoenix(raw_path)
    image = chip.image
    response = ResponseModel(Geometry.from_mstar(image.shape, chip.header))
    with threadpool_limits(limits=1, user_api="blas"):
        for method in METHODS[1:]:
            fit = extract(image, response, method=method, count=COUNT, sparse_penalty=.15)
            xy = to_display_xy(fit.parameters[:, :2], image.shape, 128)
            centers[method] = np.column_stack((xy, np.abs(fit.amplitudes)))
    for key, values in centers.items():
        if len(values) != COUNT or not np.isfinite(values).all():
            raise ValueError(f"Invalid center count or parameters for {key}: {raw_path}")
    scratch = path.with_suffix(".pending.npz")
    np.savez_compressed(scratch, **centers)
    scratch.replace(path)
    return True


def extraction(args):
    raw, display, directory = map(project_path, (args.raw, args.display, args.out))
    manifest, digest = read_v3(display)
    counts = {"train": args.train, "val": args.val, "test": args.test}
    if min(*counts.values(), args.workers) < 1:
        raise ValueError("Split counts and worker count must be positive")
    selected = draw_samples(manifest, counts, args.seed)
    metadata = {"counts_per_class": counts, "seed": args.seed, "center_count": COUNT, "methods": METHODS,
                "feature_version": 1, "manifest_sha256": digest, "dataset_version": manifest["dataset_version"],
                "raw_root": str(raw), "display_root": str(display), "class_names": manifest["class_names"],
                "samples": [vars(sample) for sample in selected]}
    directory.mkdir(parents=True, exist_ok=True)
    settings = directory / "samples.json"
    if settings.exists():
        if json.loads(settings.read_text(encoding="utf-8")) != json.loads(json.dumps(metadata)):
            raise ValueError("Output directory belongs to a different experiment")
    else:
        write_json(settings, metadata)
    jobs = [(sample, raw, display, directory / "centers") for sample in selected]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(_extract_sample, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("extract")
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--display", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--train", type=int, default=20)
    prepare.add_argument("--val", type=int, default=10)
    prepare.add_argument("--test", type=int, default=20)
    prepare.add_argument("--seed", type=int, default=20261204)
    prepare.add_argument("--workers", type=int, default=3)
    prepare.set_defaults(run=extraction)
    return cli


if __name__ == "__main__":
    options = parser().parse_args()
    options.run(options)
