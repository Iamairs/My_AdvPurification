"""Run pinned GBASC at K=40 on the published chip or compatible raw test chips."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.io import loadmat
from scipy.signal.windows import taylor
from threadpoolctl import threadpool_limits

from .__main__ import output_path, project_path, write_json
from .fit import extract, nmse
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import read_phoenix
from .reference_check import EXAMPLE, REFERENCE_COMMIT, gbasc_reconstruct, read_reference


PINNED_FILES = {
    "ASC_extract_multi_file_loop_zh.py": "9dd4ae45e97594d6487bf6313b89c0e735ef1a22c647648c61c52db844d41be1",
    "asc_model.py": "30ad11b49f07c951873be6d6d979f95f555e03a09cbed86d8a932fe99c02d86a",
    "loss.py": "a14af8253237654b27331786d86e58ef2a75a2173f885bd5415dbdc29763915a",
    f"data/{EXAMPLE}": "e5909a568c9ddd8cf65a9bc91dd53b01588e5cbe496f46d66fe0e79ac4f574fd",
}

RUNNER = """
import sys
import types
import h5py
import torch

def loadmat(path):
    with h5py.File(path, 'r') as stream:
        values = stream['specRmZeroAndWin'][:]
    return {'specRmZeroAndWin': (values['real'] + 1j * values['imag']).T.copy()}

sys.modules['hdf5storage'] = types.SimpleNamespace(loadmat=loadmat)
from ASC_extract_multi_file_loop_zh import process_single_file
torch.set_num_threads(1)
torch.manual_seed(int(sys.argv[1]))
print('device:', torch.device('cuda' if torch.cuda.is_available() else 'cpu'), flush=True)
process_single_file('data/' + sys.argv[3], sys.argv[2])
"""


def run_pinned(archive: Path, destination: Path, cases):
    import h5py

    results_by_case = []
    with tempfile.TemporaryDirectory(prefix="gbasc_reference_", dir=destination) as working_directory, tarfile.open(archive) as bundle:
        work = Path(working_directory)
        for name, digest in PINNED_FILES.items():
            with bundle.extractfile(f"ASC_extraction-{REFERENCE_COMMIT}/{name}") as stream:
                content = stream.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Reference file digest differs from pinned version: {name}")
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "ASC_extract_multi_file_loop_zh.py":
                source = content.decode("utf-8")
                if source.count("num_targets = 70") != 1:
                    raise ValueError("Expected the pinned default count assignment")
                content = source.replace("num_targets = 70", "num_targets = 40").encode("utf-8")
            path.write_bytes(content)
        (work / "run_one.py").write_text(RUNNER, encoding="utf-8")
        for name, seed, echo, is_example in cases:
            filename = EXAMPLE if is_example else f"{name}.mat"
            if not is_example:
                with h5py.File(work / "data" / filename, "w") as data:
                    values = np.empty(echo.T.shape, dtype=[("real", "f8"), ("imag", "f8")])
                    values["real"], values["imag"] = echo.T.real, echo.T.imag
                    data.create_dataset("specRmZeroAndWin", data=values)
            folder = f"seed_{seed}" if is_example else name
            results = destination / folder
            results.mkdir()
            with (results / "run.log").open("wb") as log:
                subprocess.run([sys.executable, "-X", "utf8", "run_one.py", str(seed), results.as_posix(), filename],
                               cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True,
                               env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8",
                                    "TMP": str(work), "TEMP": str(work), "MPLCONFIGDIR": str(work / "mpl")})
            results_by_case.append(loadmat(results / filename)["params"])
            print(f"Completed {folder}", flush=True)
    return results_by_case


def collect_compatible_chips(mstar_root: Path, window: np.ndarray):
    rng = np.random.default_rng(10563)
    for folder in sorted((mstar_root / "test").iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix[1:].isdigit())
        for index in rng.permutation(len(files)):
            path = files[index]
            if path.name.casefold() == "hb03335.015":
                continue
            chip = read_phoenix(path)
            if chip.image.shape != (128, 128):
                continue
            g = Geometry.from_mstar(chip.image.shape, chip.header)
            if abs(g.center_frequency_hz - 9.6e9) > 1.0e6 or abs(g.bandwidth_hz - 591e6) > 1.0e3:
                continue
            image = np.rot90(chip.image.T, 2)
            echo = fftshift(fft2(ifftshift(image)))[13:115, 13:115] / window
            yield folder.name, path.relative_to(mstar_root).as_posix(), echo
            break


def compare_local(reference: np.ndarray, window: np.ndarray) -> list[tuple[str, np.ndarray]]:
    image = fftshift(ifft2(ifftshift(reference * window), norm="ortho"))
    geometry = Geometry(image.shape, 1., 1., range_axis="x")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for name, line in (("relax", False), ("fista_relax", False), ("joint_relax", False), ("relax_line", True)):
            model = (LineResponseModel if line else ResponseModel)(geometry)
            fit = extract(image, model, method="relax" if line else name, count=40, sparse_penalty=.15)
            echo = fftshift(fft2(ifftshift(fit.reconstruction), norm="ortho")) / window
            rows.append((name, echo))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4, 38, 107])
    parser.add_argument("--mstar-root", type=Path, help="Run one independent compatible test chip per class")
    args = parser.parse_args()
    archive = project_path(args.archive)
    seeds = tuple(dict.fromkeys(args.seeds))
    reference, _ = read_reference(archive)
    destination = output_path(args.out, "reference_repeat")
    destination.mkdir(parents=True, exist_ok=False)
    window_1d = taylor(102, nbar=4, sll=35, norm=False)
    window = np.outer(window_1d, window_1d)
    if args.mstar_root is None:
        inputs = [("HB03335.015", "HB03335.015", reference, True)]
    else:
        inputs = [(label, name, echo, False) for label, name, echo in
                  collect_compatible_chips(project_path(args.mstar_root), window)]
        if not inputs:
            parser.error("No test chips matched GBASC's 128-pixel geometry, frequency and bandwidth")
    cases = [(label, seed, echo, is_example) for label, _, echo, is_example in inputs
             for seed in (seeds if is_example else seeds[:1])]
    estimates = iter(run_pinned(archive, destination, cases))
    rows = []
    for label, sample, echo, is_example in inputs:
        weighted = echo * window

        def evaluate(name: str, candidate: np.ndarray, seed: int | None = None) -> dict:
            return {"chip": sample, "class": label, "method": name, "seed": seed,
                    "weighted_nmse": nmse(candidate * window - weighted, weighted),
                    "dewindowed_nmse": nmse(candidate - echo, echo)}

        rows.extend(evaluate("gbasc", gbasc_reconstruct(next(estimates), 102), seed)
                    for seed in (seeds if is_example else seeds[:1]))
        rows.extend(evaluate(name, candidate) for name, candidate in compare_local(echo, window))
    write_json(destination / "comparison.json", {"count": 40, "reference_commit": REFERENCE_COMMIT,
                                                "fista_penalty": .15, "comparisons": rows})
    print(destination)


if __name__ == "__main__":
    main()
