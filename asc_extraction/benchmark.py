"""Compare extraction on simulated truth and on a stratified MSTAR test subset."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .__main__ import output_path, project_path, save_preview, write_json
from .fit import FitResult, extract, synthesize
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import read_phoenix

VARIANTS = {"clean": ("clean", False, False), "greedy": ("greedy", True, False),
            "relax": ("relax", True, False), "relax_fixed_alpha": ("relax", False, False),
            "omp_relax_fixed_alpha": ("omp_relax", False, False),
            "relax_line_fixed_alpha": ("relax", False, True)}
SCENARIOS = (("separated_30db", 5.0, 30, False), ("close_20db", 1.75, 20, False),
             ("close_10db", 1.75, 10, False), ("window_mismatch_20db", 1.75, 20, True))


def simulation_cases(repeats: int, seed: int):
    geometry = Geometry((48, 48), 0.67, 0.79)
    model = ResponseModel(geometry)
    lines = LineResponseModel(geometry)
    mismatch = ResponseModel(Geometry((48, 48), 0.70, 0.76, taper_db_x=29, taper_db_y=41))
    rng = np.random.default_rng(seed)
    for name, separation, snr, different_window in SCENARIOS:
        for replicate in range(repeats):
            xy = np.array([[18.6, 22.2], [18.6 + separation, 22.2], [28.4, 17.1], [33.2, 27.7]])
            xy += rng.uniform(-0.35, 0.35, xy.shape)
            params = np.column_stack((xy, rng.permutation([-1., 0., 0.5, 1.])))
            amplitude = np.array([1., 0.72, 0.55, 0.32]) * np.exp(1j * rng.uniform(-np.pi, np.pi, 4))
            image = synthesize(mismatch if different_window else model, params, amplitude)
            noise = rng.normal(size=image.shape) + 1j * rng.normal(size=image.shape)
            image += noise * np.linalg.norm(image) / (np.linalg.norm(noise) * 10 ** (snr / 20))
            yield name, str(replicate), model, image, params, amplitude
    for replicate in range(repeats):
        xy = np.array([[13.6, 17.2], [23.3, 17.2], [28.4, 28.1], [18.2, 34.7]])
        xy += rng.uniform(-0.35, 0.35, xy.shape)
        params = np.column_stack((xy, np.zeros(4), [3.8, 0, 4.4, 0], rng.uniform(0, np.pi, 4)))
        amplitude = np.array([1., 0.72, 0.55, 0.32]) * np.exp(1j * rng.uniform(-np.pi, np.pi, 4))
        image = synthesize(lines, params, amplitude)
        noise = rng.normal(size=image.shape) + 1j * rng.normal(size=image.shape)
        image += noise * np.linalg.norm(image) / (np.linalg.norm(noise) * 10)
        yield "mixed_points_lines_20db", str(replicate), model, image, params, amplitude


def real_cases(root: Path, per_class: int, seed: int, range_axis: str):
    test = root / "test"
    classes = sorted(path for path in test.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"Expected class directories under {test}")
    rng = np.random.default_rng(seed)
    for name in classes:
        chips = sorted(path for path in name.iterdir() if path.is_file() and path.suffix[1:].isdigit())
        if len(chips) < per_class:
            raise ValueError(f"Expected at least {per_class} chips in {name}")
        for index in sorted(rng.choice(len(chips), per_class, replace=False)):
            path = chips[index]
            chip = read_phoenix(path)
            geometry = Geometry.from_mstar(chip.magnitude.shape, chip.header, range_axis)
            yield "mstar_test", path.relative_to(root).as_posix(), ResponseModel(geometry), chip.image, None, None


def compare_truth(fit: FitResult, expected: np.ndarray, amplitude: np.ndarray) -> dict[str, float | int | None]:
    distance = cdist(expected[:, :2], fit.parameters[:, :2])
    # Prioritize the number of matches within one pixel before their distances.
    threshold = 1.0
    penalties = np.where(distance <= threshold, distance, len(expected) * threshold + 1)
    truth, predicted = linear_sum_assignment(penalties)
    valid = distance[truth, predicted] <= threshold
    truth, predicted = truth[valid], predicted[valid]
    hits = len(truth)
    metrics = {"matched_fraction_1px": hits / len(expected), "matched_count": hits}
    if hits:
        fitted = fit.parameters[predicted]
        matches = expected[truth]
        amplitude_ratio = fit.amplitudes[predicted] / amplitude[truth]
        metrics.update(position_mae_px=float(distance[truth, predicted].mean()),
                       alpha_mae=float(np.mean(np.abs(matches[:, 2] - fitted[:, 2]))),
                       amplitude_relative_mae=float(np.mean(np.abs(np.abs(amplitude_ratio) - 1))),
                       phase_mae_rad=float(np.mean(np.abs(np.angle(amplitude_ratio)))))
        if expected.shape[1] == 5 and fitted.shape[1] == 5:
            metrics["length_mae_px"] = float(np.mean(np.abs(fitted[:, 3] - matches[:, 3])))
            lines = (matches[:, 3] > 0) & (fitted[:, 3] >= 0.1)
            if lines.any():
                angle_error = (fitted[lines, 4] - matches[lines, 4] + np.pi / 2) % np.pi - np.pi / 2
                metrics["line_angle_mae_deg"] = float(np.rad2deg(np.abs(angle_error)).mean())
    return metrics


def summarize(rows: list[dict]) -> list[dict]:
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_group[row["scenario"], row["method"]].append(row)
    keys = ("matched_fraction_1px", "position_mae_px", "alpha_mae", "amplitude_relative_mae",
            "phase_mae_rad", "training_nmse", "holdout_nmse", "image_nmse", "elapsed_s", "failed_searches",
            "alpha_boundary_fraction", "length_mae_px", "line_angle_mae_deg", "fraction_length_above_1px")
    summary = []
    for (scenario, method), group in sorted(by_group.items()):
        record = {"scenario": scenario, "method": method, "n": len(group)}
        for key in keys:
            values = [row[key] for row in group if row.get(key) is not None]
            if values:
                record[f"{key}_mean"] = float(np.mean(values))
        summary.append(record)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mstar-root", type=Path)
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--real-count", type=int, default=12)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--holdout", type=float, default=0.20)
    parser.add_argument("--range-axis", choices=("x", "y"), default="y")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if min(args.per_class, args.repeats, args.real_count) < 1:
        parser.error("per-class, repeats, and real-count must be positive")
    cases = list(simulation_cases(args.repeats, args.seed))
    if args.mstar_root is not None:
        cases.extend(real_cases(project_path(args.mstar_root), args.per_class, args.seed, args.range_axis))

    destination = output_path(args.out, "benchmark")
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    previewed = set()
    with threadpool_limits(limits=1, user_api="blas"):
        for index, (scenario, case, model, image, truth, amplitude) in enumerate(cases):
            for variant, (method, estimate_alpha, line_atoms) in VARIANTS.items():
                count = args.real_count if truth is None else len(truth)
                response = LineResponseModel(model.geometry) if line_atoms else model
                start = perf_counter()
                fit = extract(image, response, method=method, count=count, sweeps=args.sweeps,
                              holdout_fraction=args.holdout, seed=args.seed + index, estimate_alpha=estimate_alpha)
                row = {"scenario": scenario, "sample": case, "method": variant, "count": len(fit.parameters),
                       "training_nmse": fit.training_nmse, "holdout_nmse": fit.holdout_nmse,
                       "image_nmse": fit.image_nmse, "elapsed_s": perf_counter() - start,
                       "failed_searches": fit.failed_searches,
                       "alpha_boundary_fraction": float(np.mean(np.abs(fit.parameters[:, 2]) > 1.99)) if len(fit.parameters) else None}
                if line_atoms and len(fit.parameters):
                    row["fraction_length_above_1px"] = float(np.mean(fit.parameters[:, 3] > 1))
                if truth is not None:
                    row.update(compare_truth(fit, truth, amplitude))
                rows.append(row)
                if args.preview and scenario == "mstar_test" and variant not in previewed:
                    folder = destination / variant
                    folder.mkdir()
                    save_preview(folder, image, fit)
                    previewed.add(variant)

    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (destination / "samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination / "summary.json", summarize(rows))
    write_json(destination / "settings.json", {key: str(value) if isinstance(value, Path) else value
                                                for key, value in vars(args).items()})
    print(destination)


if __name__ == "__main__":
    main()
