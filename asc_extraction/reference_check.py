"""Check one raw chip against the published GBASC echo and parameter files."""

from __future__ import annotations

import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.io import loadmat
from scipy.signal.windows import taylor
from threadpoolctl import threadpool_limits

from .__main__ import output_path, project_path, write_json
from .benchmark import VARIANTS
from .fit import extract, nmse
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import read_phoenix

REFERENCE_COMMIT = "5a322feb11f56a61a71055ba8b425a0ea8591137"
EXAMPLE = "HB03335.015_echo.mat"


def read_reference(archive: Path) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    def file_bytes(folder: str) -> io.BytesIO:
        member = f"ASC_extraction-{REFERENCE_COMMIT}/{folder}/{EXAMPLE}"
        stream = bundle.extractfile(member)
        if stream is None:
            raise ValueError(f"Expected a file at {member}")
        with stream:
            return io.BytesIO(stream.read())

    with tarfile.open(archive) as bundle:
        with h5py.File(file_bytes("data"), "r") as data:
            values = data["specRmZeroAndWin"][:]
            echo = (values["real"] + 1j * values["imag"]).T
        parameters = loadmat(file_bytes("result"))["params"]
    return echo, parameters


def gbasc_reconstruct(parameters: np.ndarray, size: int) -> np.ndarray:
    """Evaluate Luan et al.'s frequency-aspect equation on their example grid."""
    c = 3e8
    fc, bandwidth = 9.6e9, 591e6
    frequencies = np.linspace(fc - bandwidth / 2, fc + bandwidth / 2, size)[None, :, None]
    angles = np.deg2rad(np.linspace(-1.7513, 1.7513, size))[:, None, None]
    x, y, alpha, orientation, length = parameters[:, :5].real.T
    paths = x * np.cos(angles) + y * np.sin(angles)
    scale = (1j * frequencies / fc) ** alpha
    displacement = np.exp(-4j * np.pi * frequencies * paths / c)
    extent = np.sinc(2 * frequencies / c * length * np.sin(angles - np.deg2rad(orientation)))
    return np.sum(parameters[:, 5] * scale * displacement * extent, axis=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", type=Path)
    parser.add_argument("reference_archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = project_path(args.chip)
    chip = read_phoenix(source)
    reference, parameters = read_reference(project_path(args.reference_archive))
    if reference.shape != (102, 102) or chip.image.shape != (128, 128):
        raise ValueError("This check is specific to the published 128×128 HB03335.015 chip")
    window_1d = taylor(102, nbar=4, sll=35, norm=False)
    window = np.outer(window_1d, window_1d)
    transformed = np.rot90(chip.image.T, 2)
    local_spectrum = fftshift(fft2(ifftshift(transformed)))[13:115, 13:115] / window
    correlation = abs(np.vdot(local_spectrum, reference)) / (np.linalg.norm(local_spectrum) * np.linalg.norm(reference))
    factor = np.vdot(local_spectrum, reference) / np.vdot(local_spectrum, local_spectrum)
    alignment_nmse = nmse(factor * local_spectrum - reference, reference)
    if correlation < 0.9999:
        raise ValueError(f"Reference chip alignment failed: {correlation:.6f}")

    weighted = reference * window
    image = fftshift(ifft2(ifftshift(weighted), norm="ortho"))
    geometry = Geometry((102, 102), 1., 1., range_axis="x")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for count in (12, len(parameters)):
            predicted = gbasc_reconstruct(parameters[:count], len(reference))
            rows.append({"method": "GBASC_published_prefix", "count": count,
                         "weighted_nmse": nmse(predicted * window - weighted, weighted),
                         "dewindowed_nmse": nmse(predicted - reference, reference)})
            for name, (method, alpha, line) in VARIANTS.items():
                model = (LineResponseModel if line else ResponseModel)(geometry)
                fit = extract(image, model, method=method, count=count, estimate_alpha=alpha)
                recon = fftshift(fft2(ifftshift(fit.reconstruction), norm="ortho"))
                rows.append({"method": name, "count": count, "weighted_nmse": fit.image_nmse,
                             "dewindowed_nmse": nmse(recon / window - reference, reference)})
    destination = output_path(args.out, "reference_check")
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "comparison.json", {"chip": str(source), "reference_commit": REFERENCE_COMMIT,
                                                "complex_correlation": float(correlation),
                                                "alignment_nmse": alignment_nmse,
                                                "reference_scale_abs": float(abs(factor)), "comparisons": rows})
    print(destination)


if __name__ == "__main__":
    main()
