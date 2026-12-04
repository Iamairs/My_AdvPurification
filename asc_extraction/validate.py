"""Run independent simulations and split-aware MSTAR extraction comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .__main__ import output_path, project_path, write_json
from .fit import extract, nmse
from .model import Geometry, LineResponseModel, ResponseModel
from .phoenix import read_phoenix


@dataclass(frozen=True)
class Setting:
    name: str
    method: str
    alpha: bool = False
    line: bool = False
    penalty: float = 0.04
    budget: int = 12


BASELINES = (Setting("image_peaks", "peaks"), Setting("clean", "clean"),
             Setting("greedy", "greedy", alpha=True), Setting("point_relax", "relax"),
             Setting("free_alpha_relax", "relax", alpha=True), Setting("omp_relax", "omp_relax"),
             Setting("joint_relax", "joint_relax"), Setting("line_relax", "relax", line=True))

SCENARIOS = {
    # Separation (pixels), peak amplitude of second center, SNR (dB), geometry.
    "isolated": (5.0, .75, 30, "point"),
    "near_2px": (2.0, .75, 20, "point"),
    "near_1px": (1.1, .75, 20, "point"),
    "weak_near_strong": (1.7, .18, 22, "point"),
    "low_snr": (2.0, .55, 8, "point"),
    "opposing_phase": (1.3, .90, 20, "opposing"),
    "psf_mismatch": (2.0, .65, 20, "skew"),
    "correlated_clutter": (2.1, .50, 14, "clutter"),
    "mixed_segments": (5.0, .65, 22, "lines"),
}


def simulated_chip(name: str, seed: int):
    """Render points in image coordinates, independently of the fitting dictionary."""
    distance, second_amp, snr, situation = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    shape = (52, 60)
    direction = rng.uniform(-np.pi, np.pi)
    second = distance * np.array([np.cos(direction), np.sin(direction)])
    xy = np.array([[19.0, 23.0], [19.0 + second[0], 23.0 + second[1]], [30, 16], [36, 29], [40, 20]])
    xy += rng.uniform(-0.16, 0.16, xy.shape)
    angles = rng.uniform(0, np.pi, len(xy))
    lengths = np.array([3.8, 0, 4.6, 0, 0]) if situation == "lines" else np.zeros(len(xy))
    phase = rng.uniform(-np.pi, np.pi, len(xy))
    if situation == "opposing":
        phase[1] = phase[0] + np.pi
    amplitude = np.array([1., second_amp, .55, .32, .22]) * np.exp(1j * phase)
    y, x = np.indices(shape, dtype=float)
    image = np.zeros(shape, dtype=complex)
    for (cx, cy), angle, length, coefficient in zip(xy, angles, lengths, amplitude, strict=True):
        along = np.linspace(-length / 2, length / 2, 25) if length else np.zeros(1)
        dx = x[None] - cx - along[:, None, None] * np.cos(angle)
        dy = y[None] - cy - along[:, None, None] * np.sin(angle)
        if situation == "skew":
            dx = dx + .16 * dy
        wx, wy = (0.69, 0.76) if situation != "skew" else (0.58, 0.86)
        impulse = np.sinc(wx * dx) * np.sinc(wy * dy) * np.exp(-(dx ** 2 + dy ** 2) / (2 * 2.8 ** 2))
        image += coefficient * impulse.mean(axis=0)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    if situation == "clutter":
        correlated = gaussian_filter(noise.real, 1.2) + 1j * gaussian_filter(noise.imag, 1.2)
        noise = noise + correlated * 5
    image += noise * np.linalg.norm(image) / (np.linalg.norm(noise) * 10 ** (snr / 20))
    return image, Geometry(shape, .70, .77), np.column_stack((xy, lengths, angles)), np.abs(amplitude)


def match(a: np.ndarray, b: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = cdist(a, b)
    cost = np.where(distance <= threshold, distance, (len(a) + len(b) + 1) * threshold)
    i, j = linear_sum_assignment(cost)
    keep = distance[i, j] <= threshold
    return i[keep], j[keep], distance[i[keep], j[keep]]


def truth_metrics(truth: np.ndarray, strength: np.ndarray, predicted: np.ndarray) -> dict:
    i, j, distances = match(truth[:, :2], predicted[:, :2], 1.0)
    weak = strength <= .35 * strength.max()
    row = {"hit_1px": len(i) / len(truth), "weak_hit_1px": float(weak[i].sum() / weak.sum()),
           "joint_pair_hit": int(0 in i and 1 in i), "center_error_px": float(distances.mean()) if len(i) else None}
    if predicted.shape[1] == 5 and len(i):
        row["spurious_length_fraction"] = float(np.sum((truth[i, 2] == 0) & (predicted[j, 3] > 1)) / np.sum(truth[:, 2] == 0))
        extended = truth[i, 2] > 0
        if extended.any():
            row["length_error_px"] = float(np.abs(truth[i[extended], 2] - predicted[j[extended], 3]).mean())
            oriented = extended & (predicted[j, 3] > 1)
            if oriented.any():
                difference = (predicted[j[oriented], 4] - truth[i[oriented], 3] + np.pi / 2) % np.pi - np.pi / 2
                row["angle_error_deg"] = float(np.rad2deg(np.abs(difference)).mean())
    return row


def brightness_peaks(image: np.ndarray, roi: tuple[slice, slice]) -> np.ndarray:
    magnitude = np.abs(image[roi])
    peaks = (magnitude >= np.quantile(magnitude, .95)) & (magnitude == maximum_filter(magnitude, size=5))
    y, x = np.where(peaks)
    order = np.argsort(-magnitude[y, x], kind="stable")[:12]
    return np.column_stack((x[order] + roi[1].start, y[order] + roi[0].start))


def run_sample(job):
    kind, name, sample, seed, settings, repeat = job
    if kind == "synthetic":
        image, geometry, truth, strength = simulated_chip(name, seed)
    else:
        chip = read_phoenix(Path(sample))
        image = chip.image
        geometry = Geometry.from_mstar(image.shape, chip.header)
        # Use the same centered evaluation region for all methods. This is an ROI proxy.
        roi = tuple(slice(size // 4, size - size // 4) for size in image.shape)
        peaks = brightness_peaks(image, roi)
    point = ResponseModel(geometry)
    lines = LineResponseModel(geometry) if any(s.line for s in settings) else None
    rows = []
    for setting in settings:
        model = lines if setting.line else point
        count = len(truth) if kind == "synthetic" else setting.budget
        options = {"method": setting.method, "count": count, "estimate_alpha": setting.alpha,
                   "sparse_penalty": setting.penalty, "sweeps": 5, "holdout_fraction": .20}
        start = perf_counter()
        fit = extract(image, model, seed=seed, **options)
        row = {"kind": kind, "scenario": name, "sample": str(sample), "method": setting.name,
               "budget": count, "fit_seconds": perf_counter() - start, "holdout_nmse": fit.holdout_nmse,
               "image_nmse": fit.image_nmse, "n_centers": len(fit.parameters), "optimizer_flags": fit.failed_searches}
        if kind == "synthetic":
            row.update(truth_metrics(truth, strength, fit.parameters))
        else:
            _, matched, _ = match(peaks, fit.parameters[:, :2], 1.5)
            row["bright_peak_coverage"] = len(matched) / len(peaks) if len(peaks) else None
            row["center_roi_nmse"] = nmse((fit.reconstruction - image)[roi], image[roi])
            if repeat:
                second = extract(image, model, seed=seed + 96_523, **options)
                i, _, distances = match(fit.parameters[:, :2], second.parameters[:, :2], 1.0)
                row["repeatable_1px"] = len(i) / count
                row["repeat_offset_px"] = float(distances.mean()) if len(i) else None
        rows.append(row)
    return rows


def choose_real(root: Path, partition: str, count: int, rng: np.random.Generator):
    for folder in sorted((root / partition).iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix[1:].isdigit())
        for index in sorted(rng.choice(len(files), count, replace=False)):
            yield files[index]


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault((row["kind"], row["scenario"], row["method"], row["budget"]), []).append(row)
        if row["kind"] == "synthetic":
            groups.setdefault((row["kind"], "all", row["method"], row["budget"]), []).append(row)
    output = []
    for (kind, scenario, method, budget), samples in sorted(groups.items()):
        averages = {"kind": kind, "scenario": scenario, "method": method, "budget": budget, "n": len(samples)}
        for key in sorted(set().union(*samples) - {"kind", "scenario", "sample", "method", "budget"}):
            values = [sample[key] for sample in samples if sample.get(key) is not None]
            if values:
                averages[key] = float(np.mean(values))
        output.append(averages)
    return output


def read_journal(path: Path) -> tuple[int, list[dict]]:
    rows = []
    count = 0
    if not path.exists():
        return count, rows
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            rows.extend(json.loads(line.decode("utf-8")))
            count += 1
    return count, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mstar-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--tuned", type=Path, help="tune-stage summary.json for test-stage selection")
    parser.add_argument("--per-class", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.per_class, args.repeats, args.workers) < 1:
        parser.error("per-class, repeats and workers must be positive")
    partition = "train" if args.stage == "tune" else "test"
    selection = {}
    if args.stage == "tune":
        seed = 51_014
        simulations = tuple(Setting(f"fista_{p}", "fista_relax", penalty=p) for p in (.015, .04, .08, .15))
        actual = (*simulations, *(Setting("point_relax", "relax", budget=k) for k in (12, 24, 40)))
    else:
        if args.tuned is None:
            parser.error("test stage requires --tuned")
        tune = json.loads(project_path(args.tuned).read_text(encoding="utf-8"))
        ranking = sorted((row for row in tune if row["scenario"] == "all"),
                         key=lambda row: (-row["hit_1px"], -row["weak_hit_1px"], row["center_error_px"]))
        penalty = float(ranking[0]["method"].split("_")[-1])
        selection = {"fista_penalty": penalty, "source": str(args.tuned)}
        seed = 2_650_327
        simulations = (*BASELINES, Setting("fista_relax", "fista_relax", penalty=penalty))
        actual = (*simulations, *(Setting("point_relax", "relax", budget=k) for k in (24, 40)))
    rng = np.random.default_rng(seed)
    jobs = [("synthetic", name, i, int(rng.integers(2**31)), simulations, False)
            for name in SCENARIOS for i in range(args.repeats)]
    jobs.extend(("mstar", partition, chip, int(rng.integers(2**31)), actual, args.stage == "test")
                for chip in choose_real(project_path(args.mstar_root), partition, args.per_class, rng))

    destination = output_path(args.out, "validation")
    settings_path = destination / "settings.json"
    settings = {"stage": args.stage, "per_class": args.per_class, "repeats": args.repeats,
                "mstar_root": str(project_path(args.mstar_root)), "seed": seed, "selection": selection}
    if args.resume:
        if args.out is None or json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            parser.error("resume requires the same dataset, stage, counts, selection and output directory")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        write_json(settings_path, settings)
    journal_path = destination / "completed.jsonl"
    completed, rows = read_journal(journal_path)
    with (journal_path.open("a", encoding="utf-8", newline="\n") as journal,
          threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=args.workers) as pool):
        for index, result in enumerate(pool.map(run_sample, jobs[completed:]), completed + 1):
            rows.extend(result)
            journal.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            journal.flush()
            if index % 30 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)}", flush=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (destination / "samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination / "summary.json", summarize(rows))
    print(destination)


if __name__ == "__main__":
    main()
