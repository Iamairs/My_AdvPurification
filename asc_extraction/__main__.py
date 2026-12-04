"""Run ASC extraction on a Phoenix chip and save numeric results."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .fit import METHODS, FitResult, extract
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import PhoenixChip, read_phoenix

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def output_path(path: Path | None, name: str) -> Path:
    if path is not None:
        return project_path(path)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return PROJECT_ROOT / "outputs" / "asc_extraction" / name / timestamp


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_fit(destination: Path, source: Path, chip: PhoenixChip, model: ResponseModel,
             fit: FitResult, options: dict[str, object], elapsed: float) -> None:
    rows = []
    for parameters, amplitude in zip(fit.parameters, fit.amplitudes, strict=True):
        row = dict(zip(model.parameter_names, parameters, strict=True))
        if "length_px" in row and row["length_px"] < 0.1:
            row["angle_rad"] = None
        row.update(amplitude_abs=abs(amplitude), phase_rad=np.angle(amplitude),
                   amplitude_real=amplitude.real, amplitude_imag=amplitude.imag)
        rows.append(row)
    image = chip.image
    np.savez_compressed(destination / "arrays.npz", original=image, reconstructed=fit.reconstruction,
                        residual=image - fit.reconstruction, parameters=fit.parameters, amplitudes=fit.amplitudes)
    write_json(destination / "fit.json", {
        "input": str(source), "geometry": asdict(model.geometry), "options": options,
        "coordinates": "native, zero-based, x=column, y=row",
        "parameter_columns": model.parameter_names,
        "fit": {"training_nmse": fit.training_nmse, "frequency_holdout_nmse": fit.holdout_nmse,
                "complex_image_nmse": fit.image_nmse, "runtime_seconds": elapsed,
                "converged_searches": fit.converged_searches, "failed_searches": fit.failed_searches},
        "centers": rows,
    })


def save_preview(destination: Path, image: np.ndarray, fit: FitResult) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    peak = max(np.max(np.abs(image)), np.finfo(float).tiny)
    for axis, values, label in zip(axes, (image, fit.reconstruction, image - fit.reconstruction),
                                   ("Input / fitted centers", "Reconstruction", "Residual"), strict=True):
        db = 20 * np.log10(np.maximum(np.abs(values) / peak, 0.01))
        axis.imshow(db, cmap="gray", vmin=-40, vmax=0, origin="upper")
        axis.set_title(label)
    axes[0].scatter(fit.parameters[:, 0], fit.parameters[:, 1], facecolors="none", edgecolors="cyan", s=26)
    if fit.parameters.shape[1] == 5:
        for x, y, _, length, angle in fit.parameters:
            if length >= 0.1:
                dx, dy = (length / 2) * np.array([np.cos(angle), np.sin(angle)])
                axes[0].plot([x - dx, x + dx], [y - dy, y + dy], color="cyan", linewidth=0.8)
    figure.savefig(destination / "preview.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", type=Path)
    parser.add_argument("--method", choices=METHODS, default="relax")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--range-axis", choices=("x", "y"), default="y")
    parser.add_argument("--estimate-alpha", action="store_true")
    parser.add_argument("--line-atoms", action="store_true")
    parser.add_argument("--sparse-penalty", type=float, default=0.04)
    parser.add_argument("--holdout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    source = project_path(args.chip)
    if args.line_atoms and args.method in {"clean", "peaks", "joint_relax"}:
        parser.error(f"--line-atoms is unavailable with {args.method}")
    if args.estimate_alpha and args.method == "joint_relax":
        parser.error("--estimate-alpha is unavailable with joint_relax")
    chip = read_phoenix(source)
    geometry = Geometry.from_mstar(chip.magnitude.shape, chip.header, args.range_axis)
    options = {"method": args.method, "count": args.count, "sweeps": args.sweeps,
               "holdout_fraction": args.holdout, "seed": args.seed, "estimate_alpha": args.estimate_alpha,
               "sparse_penalty": args.sparse_penalty}
    model = (LineResponseModel if args.line_atoms else ResponseModel)(geometry)
    start = perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        fit = extract(chip.image, model, **options)
    elapsed = perf_counter() - start
    destination = output_path(args.out, args.method)
    destination.mkdir(parents=True, exist_ok=False)
    save_fit(destination, source, chip, model, fit, {**options, "line_atoms": args.line_atoms}, elapsed)
    if args.preview:
        save_preview(destination, chip.image, fit)
    print(destination)


if __name__ == "__main__":
    main()
