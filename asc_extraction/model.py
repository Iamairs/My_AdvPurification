"""Locally focused, two-dimensional complex scattering response model."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import taylor

C = 299_792_458.0


@dataclass(frozen=True)
class Geometry:
    shape: tuple[int, int]
    span_x: float
    span_y: float
    range_axis: str = "y"
    center_frequency_hz: float = 9.6e9
    bandwidth_hz: float = 591e6
    taper_db_x: float | None = 35.0
    taper_db_y: float | None = 35.0

    @classmethod
    def from_mstar(cls, shape: tuple[int, int], header: dict[str, str], range_axis: str = "y") -> Geometry:
        def number(key: str) -> float:
            return float(header[key].split()[0])

        def ghz(key: str) -> float:
            if not header[key].lower().endswith(" ghz"):
                raise ValueError(f"Expected GHz for {key}: {header[key]}")
            return number(key) * 1e9

        def taper(key: str) -> float:
            match = re.fullmatch(r"\s*-?(\d+(?:\.\d+)?)\s*dB[_ ]Taylor\s*", header[key], re.IGNORECASE)
            if match is None:
                raise ValueError(f"Unsupported MSTAR window for {key}: {header[key]}")
            return float(match.group(1))

        bandwidth = ghz("Bandwidth")
        spans = (2 * bandwidth * number("RangePixelSpacing") / C,
                 number("CrossRangePixelSpacing") / number("CrossRangeResolution"))
        tapers = (taper("RangeWeighting"), taper("CrossRangeWeighting"))
        if range_axis == "y":
            spans, tapers = spans[::-1], tapers[::-1]
        return cls(shape, *spans, range_axis, ghz("CenterFrequency"), bandwidth, *tapers)

    def __post_init__(self) -> None:
        if min(self.shape) < 3 or not (0 < self.span_x <= 1 and 0 < self.span_y <= 1):
            raise ValueError("Expected a chip of at least 3x3 and frequency spans in (0, 1]")
        if self.range_axis not in {"x", "y"}:
            raise ValueError("range_axis must be x or y")
        if not 0 < self.bandwidth_hz < 2 * self.center_frequency_hz:
            raise ValueError("Expected a positive radar band entirely above zero frequency")


def _axis_weights(frequency: np.ndarray, span: float, taper_db: float | None) -> np.ndarray:
    weight = np.zeros_like(frequency)
    ordered = np.argsort(frequency)
    indices = ordered[np.abs(frequency[ordered]) <= span / 2]
    weight[indices] = 1 if taper_db is None else taylor(len(indices), nbar=4, sll=taper_db)
    return weight


class ResponseModel:
    parameter_names = ("x_px", "y_px", "alpha")

    def __init__(self, geometry: Geometry):
        self.geometry = geometry
        rows, cols = self.shape = geometry.shape
        fx = np.fft.fftfreq(cols)
        fy = np.fft.fftfreq(rows)
        self.window = np.outer(_axis_weights(fy, geometry.span_y, geometry.taper_db_y),
                               _axis_weights(fx, geometry.span_x, geometry.taper_db_x))
        self.support = self.window > 0
        self.weight = self.window[self.support]
        self.fx = np.broadcast_to(fx, self.shape)[self.support]
        self.fy = np.broadcast_to(fy[:, None], self.shape)[self.support]
        range_frequency, span = ((self.fx, geometry.span_x) if geometry.range_axis == "x"
                                 else (self.fy, geometry.span_y))
        ratio = range_frequency * (geometry.bandwidth_hz / (span * geometry.center_frequency_hz))
        self.log_frequency = np.log1p(ratio)

    def atoms(self, parameters: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        return np.column_stack([self.atom(p, mask) for p in parameters])

    def atom(self, parameters: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        fx, fy, weight, log_frequency = self._grid(mask)
        x, y, alpha = parameters
        return weight * np.exp(alpha * log_frequency - 2j * np.pi * (fx * x + fy * y))

    def atom_with_derivatives(self, parameters: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        fx, fy, weight, log_frequency = self._grid(mask)
        x, y, alpha = parameters
        atom = weight * np.exp(alpha * log_frequency - 2j * np.pi * (fx * x + fy * y))
        return atom, (-2j * np.pi * fx * atom, -2j * np.pi * fy * atom, log_frequency * atom)

    def _grid(self, mask: np.ndarray | None) -> tuple[np.ndarray, ...]:
        grid = self.fx, self.fy, self.weight, self.log_frequency
        return grid if mask is None else tuple(axis[mask] for axis in grid)


class LineResponseModel(ResponseModel):
    """Approximate a distributed center by a uniformly illuminated image-plane segment."""

    parameter_names = ResponseModel.parameter_names + ("length_px", "angle_rad")

    def atom(self, parameters: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        length, angle = parameters[3:]
        fx, fy, _, _ = self._grid(mask)
        direction = fx * np.cos(angle) + fy * np.sin(angle)
        return super().atom(parameters[:3], mask) * np.sinc(length * direction)

    def atom_with_derivatives(self, parameters: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        length, angle = parameters[3:]
        fx, fy, _, _ = self._grid(mask)
        point, point_derivatives = super().atom_with_derivatives(parameters[:3], mask)
        direction = fx * np.cos(angle) + fy * np.sin(angle)
        tangent = -fx * np.sin(angle) + fy * np.cos(angle)
        argument = np.pi * length * direction
        envelope = np.sinc(length * direction)
        derivative = -argument / 3
        away_from_zero = np.abs(argument) > 1e-4
        z = argument[away_from_zero]
        derivative[away_from_zero] = (z * np.cos(z) - np.sin(z)) / z ** 2
        slope = np.pi * point * derivative
        derivatives = tuple(part * envelope for part in point_derivatives)
        return point * envelope, derivatives + (slope * direction, slope * length * tangent)
