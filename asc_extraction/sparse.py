"""Sparse complex deconvolution on an integer pixel grid using FISTA."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import maximum_filter

from .model import ResponseModel


def candidate_positions(model: ResponseModel, target: np.ndarray, mask: np.ndarray, count: int,
                        penalty_fraction: float, iterations: int = 80) -> np.ndarray:
    # A maps an image-plane coefficient grid into the observed, windowed FFT.
    observed_window = np.zeros(model.shape)
    observed_window[model.support] = model.weight * mask
    weighted_data = np.zeros(model.shape, dtype=complex)
    weighted_data[observed_window > 0] = model.weight[mask] * target
    kernel = observed_window ** 2
    lipschitz = kernel.max()
    backprojection = ifft2(weighted_data, norm="ortho")
    threshold = penalty_fraction * np.abs(backprojection).max() / lipschitz

    solution = np.zeros_like(backprojection)
    lookahead = solution.copy()
    momentum = 1.0
    for _ in range(iterations):
        gradient = ifft2(kernel * fft2(lookahead, norm="ortho"), norm="ortho") - backprojection
        point = lookahead - gradient / lipschitz
        magnitude = np.abs(point)
        shrinkage = np.maximum(magnitude - threshold, 0) / np.maximum(magnitude, np.finfo(float).tiny)
        updated = point * shrinkage
        next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
        lookahead = updated + ((momentum - 1) / next_momentum) * (updated - solution)
        solution, momentum = updated, next_momentum

    return peak_positions(np.abs(solution), count, len(model.parameter_names))


def peak_positions(score: np.ndarray, count: int, parameter_count: int) -> np.ndarray:
    peaks = (score > 0) & (score == maximum_filter(score, size=3, mode="wrap"))
    candidates = np.flatnonzero(peaks)
    best = candidates[np.argsort(-score.ravel()[candidates], kind="stable")[:count]]
    y, x = np.unravel_index(best, score.shape)
    parameters = np.zeros((len(best), parameter_count))
    parameters[:, 0], parameters[:, 1] = x, y
    return parameters
