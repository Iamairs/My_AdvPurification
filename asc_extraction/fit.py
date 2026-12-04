"""Extract complex scattering centers with greedy, sparse, or joint refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.optimize import minimize

from .model import LineResponseModel, ResponseModel
from .sparse import candidate_positions, peak_positions

METHODS = ("peaks", "clean", "greedy", "relax", "omp_relax", "fista_relax", "joint_relax")
RELAX_METHODS = {"relax", "omp_relax", "fista_relax", "joint_relax"}


@dataclass(frozen=True)
class FitResult:
    parameters: np.ndarray
    amplitudes: np.ndarray
    reconstruction: np.ndarray
    training_nmse: float
    holdout_nmse: float | None
    image_nmse: float
    converged_searches: int
    failed_searches: int


def nmse(residual: np.ndarray, target: np.ndarray) -> float:
    energy = np.sum(np.abs(target) ** 2)
    return float(np.sum(np.abs(residual) ** 2) / energy) if energy > 0 else 0.0


def synthesize(model: ResponseModel, parameters: np.ndarray, amplitudes: np.ndarray) -> np.ndarray:
    spectrum = np.zeros(model.shape, dtype=complex)
    if len(parameters):
        spectrum[model.support] = model.atoms(parameters) @ amplitudes
    return ifft2(spectrum, norm="ortho")


def _optimal_amplitudes(atoms: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(atoms, spectrum, rcond=1e-8)[0]


def _refine_joint_positions(model: ResponseModel, parameters: np.ndarray, mask: np.ndarray,
                            spectrum: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Eliminate complex coefficients and minimize over all point positions together."""
    rows, cols = model.shape
    fx, fy = model.fx[mask], model.fy[mask]
    basis_x, basis_y = -2j * np.pi * fx[:, None], -2j * np.pi * fy[:, None]
    energy = np.vdot(spectrum, spectrum).real
    start = parameters[:, :2].ravel()
    limits = np.tile([cols - 1, rows - 1], len(parameters))
    bounds = list(zip(np.maximum(start - 2, 0), np.minimum(start + 2, limits), strict=True))
    window = model.weight[mask, None]

    def variable_projection(positions: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        xy = positions.reshape(-1, 2)
        atoms = window * np.exp(basis_x * xy[:, 0] + basis_y * xy[:, 1])
        coeff = _optimal_amplitudes(atoms, spectrum)
        residual = spectrum - atoms @ coeff
        common = -2 * residual.conj()[:, None] * atoms * coeff / energy
        gradient = np.column_stack(((common * basis_x).sum(axis=0).real,
                                    (common * basis_y).sum(axis=0).real)).ravel()
        return np.vdot(residual, residual).real / energy, gradient, coeff

    def objective(positions: np.ndarray) -> tuple[float, np.ndarray]:
        loss, gradient, _ = variable_projection(positions)
        return loss, gradient

    baseline, _, amplitudes = variable_projection(start)
    fit = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": 30, "ftol": 1e-10, "gtol": 1e-7})
    output = parameters.copy()
    if np.isfinite(fit.fun) and fit.fun <= baseline:
        output[:, :2] = fit.x.reshape(-1, 2)
        _, _, amplitudes = variable_projection(fit.x)
    return output, amplitudes, bool(fit.success)


def _best_integer_position(model: ResponseModel, residual: np.ndarray, mask: np.ndarray,
                           centers: list[np.ndarray]) -> np.ndarray:
    grid = np.zeros(model.shape, dtype=complex)
    support = model.support.copy()
    support[model.support] = mask
    grid[support] = residual * model.weight[mask]
    matched = np.abs(ifft2(grid, norm="ortho"))
    for x, y, *_ in centers:
        matched[int(round(y)), int(round(x))] = -1
    y, x = np.unravel_index(np.argmax(matched), model.shape)
    position = np.zeros(len(model.parameter_names))
    position[:2] = x, y
    return position


def _refine(model: ResponseModel, residual: np.ndarray, mask: np.ndarray, start: np.ndarray,
            estimate_alpha: bool) -> tuple[np.ndarray, complex, bool]:
    energy = np.vdot(residual, residual).real
    rows, cols = model.shape
    x, y = start[:2]
    bounds = [(max(0.0, x - 1.5), min(cols - 1.0, x + 1.5)),
              (max(0.0, y - 1.5), min(rows - 1.0, y + 1.5)),
              (-2.0, 2.0) if estimate_alpha else (0.0, 0.0)]
    line = isinstance(model, LineResponseModel)
    if line:
        bounds.extend(((0.0, 6.0), (None, None)))

    def projection(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        atom, derivatives = model.atom_with_derivatives(parameters, mask)
        norm2 = np.vdot(atom, atom).real
        corr = np.vdot(atom, residual)
        amp = corr / norm2
        remainder = residual - amp * atom
        gradient = [-2.0 * np.vdot(remainder, amp * derivative).real / energy
                    for derivative in derivatives]
        return -abs(corr) ** 2 / (norm2 * energy), np.asarray(gradient)

    if energy <= np.finfo(float).tiny:
        return start, 0j, True
    initial = start
    before = projection(start)[0]
    if line and start[3] < 0.1:
        for angle in np.arange(4) * np.pi / 4:
            candidate = np.r_[start[:3], 1.25, angle]
            score = projection(candidate)[0]
            if score < before:
                before, initial = score, candidate

    result = minimize(projection, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                      options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-8})
    parameters = result.x if np.isfinite(result.fun) and result.fun <= before else initial
    if line:
        parameters[4] %= np.pi
    atom = model.atom(parameters, mask)
    return parameters, np.vdot(atom, residual) / np.vdot(atom, atom).real, bool(result.success)


def extract(image: np.ndarray, model: ResponseModel, *, method: str, count: int,
            sweeps: int = 5, holdout_fraction: float = 0.0, seed: int = 0,
            estimate_alpha: bool = False, sparse_penalty: float = 0.04) -> FitResult:
    if method not in METHODS:
        raise ValueError(f"Expected method from {METHODS}")
    if image.shape != model.shape or not np.iscomplexobj(image) or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2-D complex image matching the model shape")
    if count < 1 or count > image.size or sweeps < 0 or not 0 <= holdout_fraction < 1:
        raise ValueError("Invalid count, sweep count, or holdout fraction")
    if method == "joint_relax" and (isinstance(model, LineResponseModel) or estimate_alpha):
        raise ValueError("Joint refinement is defined for the fixed-alpha point model")
    if method == "fista_relax" and not 0 < sparse_penalty < 1:
        raise ValueError("Expected a sparse penalty fraction in (0, 1)")

    spectrum = fft2(np.asarray(image, dtype=np.complex128), norm="ortho")[model.support]
    mask = np.ones(len(spectrum), dtype=bool)
    if holdout_fraction:
        held = np.random.default_rng(seed).choice(len(mask), int(len(mask) * holdout_fraction), replace=False)
        mask[held] = False
    nonlinear_count = len(model.parameter_names) - int(not estimate_alpha)
    variable_count = 4 if method in {"peaks", "clean"} else 2 + nonlinear_count
    if 2 * int(mask.sum()) < variable_count * count:
        raise ValueError("Insufficient observed frequency samples for requested count")
    target = spectrum[mask]
    residual = target.copy()
    centers: list[np.ndarray] = []
    amplitudes: list[complex] = []
    converged = failed = 0
    energy = np.vdot(target, target).real
    candidates = (candidate_positions(model, target, mask, count, sparse_penalty)
                  if method == "fista_relax" and energy > 0 else [])
    if method == "peaks":
        observed = np.zeros(model.shape, dtype=complex)
        observed[model.support] = np.where(mask, spectrum, 0)
        candidates = peak_positions(np.abs(ifft2(observed, norm="ortho")), count, len(model.parameter_names))
    for index in range(count):
        if np.vdot(residual, residual).real <= energy * 1e-14:
            break
        start = (candidates[index] if index < len(candidates)
                 else _best_integer_position(model, residual, mask, centers))
        if method in {"peaks", "clean", "omp_relax", "fista_relax"}:
            center = start
            atom = model.atom(center, mask)
            amplitude = np.vdot(atom, residual) / np.vdot(atom, atom).real
        else:
            center, amplitude, ok = _refine(model, residual, mask, start, estimate_alpha)
            atom = model.atom(center, mask)
            converged += ok
            failed += not ok
        centers.append(center)
        amplitudes.append(amplitude)
        residual -= amplitude * atom
        if method == "omp_relax":
            matrix = model.atoms(np.asarray(centers), mask)
            values = _optimal_amplitudes(matrix, target)
            residual = target - matrix @ values

    if centers and method in RELAX_METHODS:
        matrix = model.atoms(np.asarray(centers), mask)
        values = _optimal_amplitudes(matrix, target)
        residual = target - matrix @ values
        for _ in range(sweeps):
            previous = np.vdot(residual, residual).real
            for index, center in enumerate(centers):
                partial = residual + values[index] * matrix[:, index]
                refined, value, ok = _refine(model, partial, mask, center, estimate_alpha)
                centers[index], values[index] = refined, value
                matrix[:, index] = model.atom(refined, mask)
                residual = partial - value * matrix[:, index]
                converged += ok
                failed += not ok
            values = _optimal_amplitudes(matrix, target)
            residual = target - matrix @ values
            if previous - np.vdot(residual, residual).real <= energy * 1e-8:
                break
        if method == "joint_relax":
            joint, values, ok = _refine_joint_positions(model, np.asarray(centers), mask, target)
            centers = list(joint)
            residual = target - model.atoms(joint, mask) @ values
            converged += ok
            failed += not ok
        amplitudes = values.tolist()
    if centers and method == "peaks":
        matrix = model.atoms(np.asarray(centers), mask)
        values = _optimal_amplitudes(matrix, target)
        amplitudes = values.tolist()
        residual = target - matrix @ values

    parameters = np.asarray(centers).reshape(-1, len(model.parameter_names))
    values = np.asarray(amplitudes, dtype=complex)
    reconstruction = synthesize(model, parameters, values)
    fit_spectrum = fft2(reconstruction, norm="ortho")[model.support]
    held_nmse = nmse(fit_spectrum[~mask] - spectrum[~mask], spectrum[~mask]) if (~mask).any() else None
    return FitResult(parameters, values, reconstruction, nmse(residual, target), held_nmse,
                     nmse(reconstruction - image, image), converged, failed)
