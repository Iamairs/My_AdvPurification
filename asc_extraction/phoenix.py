"""Read the two-plane, big-endian Phoenix format used by the MSTAR SOC chips."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PhoenixChip:
    magnitude: np.ndarray
    phase: np.ndarray
    header: dict[str, str]

    @property
    def image(self) -> np.ndarray:
        return self.magnitude * np.exp(1j * self.phase)


def read_phoenix(path: str | Path) -> PhoenixChip:
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(4096)
        length = re.search(rb"(?m)^PhoenixHeaderLength[ \t]*=[ \t]*(\d+)", prefix)
        if length is None:
            raise ValueError(f"Missing PhoenixHeaderLength: {path}")
        offset = int(length.group(1))
        file_size = path.stat().st_size
        if not 0 < offset < file_size:
            raise ValueError(f"Invalid Phoenix header length {offset}: {path}")
        stream.seek(0)
        header_text = stream.read(offset).decode("utf-8")
        if "[EndofPhoenixHeader]" not in header_text:
            raise ValueError(f"Missing Phoenix end marker: {path}")
        header = {
            key.strip(): value.strip()
            for line in header_text.splitlines()
            if "=" in line
            for key, _, value in [line.partition("=")]
        }
        try:
            rows = int(header["NumberOfRows"])
            cols = int(header["NumberOfColumns"])
            signal_size = int(header["PhoenixSigSize"])
            native_header_size = int(header.get("native_header_length", "0"))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Incomplete Phoenix header: {path}") from exc
        expected = offset + rows * cols * 2 * 4
        if min(rows, cols) <= 0 or native_header_size != 0 or file_size != expected or signal_size != expected:
            raise ValueError(f"Expected two contiguous float32 planes: {path}")
        payload = stream.read()
    planes = np.frombuffer(payload, dtype=">f4").reshape(2, rows, cols).astype(np.float32)
    magnitude, phase = planes
    if not np.isfinite(planes).all() or np.any(magnitude < 0):
        raise ValueError(f"Invalid magnitude or phase plane: {path}")
    return PhoenixChip(magnitude, phase, header)
