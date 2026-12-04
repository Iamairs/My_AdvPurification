"""Prepare the Zhou et al. three-class protocol and approximate ASC schematic maps."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.fft import fft2, ifft2
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from .__main__ import project_path, write_json
from .fit import _optimal_amplitudes, _refine
from .model import Geometry, LineResponseModel
from .phoenix import read_phoenix


CLASSES = ("BMP2", "BTR70", "T72")
SOURCES = {
    "train": {"BMP2": (("eoc-2-vv", "BMP2-C21", 233),),
              "BTR70": (("soc", "BTR70", 233),), "T72": (("soc", "T72", 232),)},
    "test": {"BMP2": (("eoc-2-vv", "BMP2-C21", 196), ("eoc-2-vv", "BMP2-9566", 196), ("soc", "BMP2", 195)),
             "BTR70": (("soc", "BTR70", 196),),
             "T72": (("soc", "T72", 196), ("eoc-2-cv", "T72-S7", 191), ("eoc-2-vv", "T72-812", 195))},
}
SERIALS = {"BMP2-C21": "c21", "BMP2-9566": "9566", "BMP2": "9563", "BTR70": "c71",
           "T72": "132", "T72-S7": "s7", "T72-812": "812"}
ALPHAS = np.asarray([-1, -.5, 0, .5, 1.])
# Fixed different colors for the eight (geometry, alpha) types in Table 1.
COLORS = np.asarray([[.10, .30, 1.], [.25, .70, 1.], [1., .90, .15], [.30, 1., .25],
                     [1., .20, .18], [.85, .10, .85], [.15, 1., .70], [1., .48, .10]])


@dataclass(frozen=True)
class RawSample:
    source: str
    label: str
    split: str
    serial: str


def index_samples(root: Path) -> list[RawSample]:
    samples = []
    for split, classes in SOURCES.items():
        for label, groups in classes.items():
            for dataset, folder, count in groups:
                base = root / dataset / "raw"
                angle = "17" if split == "train" else "15"
                files = []
                for path in sorted(base.glob(f"*/{folder}/HB*")):
                    if path.is_file():
                        with path.open("rb") as stream:
                            header = stream.read(4096)
                        match = re.search(rb"(?m)^DesiredDepression[ \t]*=[ \t]*(\d+)", header)
                        if match and match.group(1).decode("ascii") == angle:
                            files.append(path)
                if len(files) != count:
                    raise ValueError(f"{base} has {len(files)} chips, expected Table 2 count {count}")
                samples.extend(RawSample(path.relative_to(root).as_posix(), label, split, SERIALS[folder]) for path in files)
    return samples


def pursuit(image: np.ndarray, model: LineResponseModel, count: int) -> tuple[np.ndarray, np.ndarray]:
    """FFT dictionary matching, local continuous refinement, and cumulative complex LS."""
    mask = np.ones(len(model.weight), dtype=bool)
    target = fft2(np.asarray(image, dtype=np.complex128), norm="ortho")[model.support]
    shape_codes = np.array([[0, 0, 0, length, angle]
                            for length in (2., 4.) for angle in np.arange(4) * np.pi / 4])
    dictionary = model.atoms(np.vstack((np.zeros(5), shape_codes)))
    filters = dictionary.conj() / np.linalg.norm(dictionary, axis=0)
    scratch = np.zeros((*model.shape, filters.shape[1]), dtype=complex)
    codes = np.vstack((np.zeros(5), shape_codes))
    matrix = np.empty((len(target), count), dtype=complex)
    centers = []
    residual = target.copy()
    for k in range(count):
        scratch[model.support] = residual[:, None] * filters
        scores = np.abs(ifft2(scratch, axes=(0, 1), norm="ortho"))
        for center in centers:
            x, y = np.rint(center[:2]).astype(int)
            scores[y, x] = -1
        y, x, shape = np.unravel_index(scores.argmax(), scores.shape)
        start = codes[shape].copy()
        start[:2] = x, y
        center, _, _ = _refine(model, residual, mask, start, True)
        # Choose a discrete exponent compatible with the schematic-table point/line types.
        exponents = ALPHAS[ALPHAS >= -.5] if center[3] >= 1 else ALPHAS[ALPHAS != -.5]
        center[2] = exponents[np.abs(exponents - center[2]).argmin()]
        centers.append(center)
        matrix[:, k] = model.atom(center)
        coefficients = _optimal_amplitudes(matrix[:, :k + 1], target)
        residual = target - matrix[:, :k + 1] @ coefficients
    return np.asarray(centers), coefficients


def icon_map(centers: np.ndarray, native_shape: tuple[int, int], size: int = 128) -> np.ndarray:
    output = np.zeros((size, size, 3), dtype=np.float32)
    rows, cols = native_shape
    for x, y, alpha, length, angle in centers:
        extended = length >= 1
        palette = ({-.5: 5, 0.: 6, .5: 7, 1.: 4} if extended else {-1.: 0, 0.: 1, .5: 2, 1.: 3})
        color = COLORS[palette[float(alpha)]]
        offsets = np.linspace(-length / 2, length / 2, 18) if extended else np.zeros(1)
        px = (y + offsets * np.sin(angle) + .5) * size / rows - .5
        py = (x + offsets * np.cos(angle) + .5) * size / cols - .5
        ix = np.rint(px).astype(int).clip(0, size - 1)
        iy = np.rint(py).astype(int).clip(0, size - 1)
        output[iy, ix] = np.maximum(output[iy, ix], color)
    raster = gaussian_filter(output, sigma=(.7, .7, 0), mode="constant")
    return np.rint(255 * np.clip(raster * 3, 0, 1)).astype(np.uint8)


def _prepare(job):
    root, sample, out = job
    source = root / sample.source
    path = out / sample.split / sample.label / (source.name + ".npz")
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    chip = read_phoenix(source)
    if (chip.header["TargetSerNum"].casefold() != sample.serial
            or int(float(chip.header["DesiredDepression"])) != (17 if sample.split == "train" else 15)):
        raise ValueError(f"Header failed serial and depression check: {source}")
    image = chip.image
    model = LineResponseModel(Geometry.from_mstar(image.shape, chip.header))
    with threadpool_limits(limits=1, user_api="blas"):
        centers, coefficients = pursuit(image, model, 15)
    amplitude = Image.fromarray(chip.magnitude.T.copy()).resize((128, 128), Image.Resampling.BILINEAR)
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(temporary, amplitude=np.asarray(amplitude), asc=icon_map(centers, image.shape),
                        digest=hashlib.sha256(source.read_bytes()).hexdigest(), centers=centers, coefficients=coefficients)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root, out = map(project_path, (args.dataset, args.out))
    samples = index_samples(root)
    metadata = {"dataset": str(root), "class_names": CLASSES, "samples": [asdict(sample) for sample in samples],
                "paper_doi": "10.3390/rs13245121", "center_count": 15, "variant": "local_compact_dictionary_v1"}
    out.mkdir(parents=True, exist_ok=True)
    settings = out / "samples.json"
    if settings.exists() and json.loads(settings.read_text(encoding="utf-8")) != json.loads(json.dumps(metadata)):
        raise ValueError("Output directory belongs to a different three-class configuration")
    if not settings.exists():
        write_json(settings, metadata)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(root, sample, out / "features") for sample in samples]
        for count, _ in enumerate(pool.map(_prepare, jobs), 1):
            if count % 50 == 0 or count == len(samples):
                print(f"{count}/{len(samples)}", flush=True)


if __name__ == "__main__":
    main()
