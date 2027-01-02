"""Lossless array storage for the per-image control scores. No model or image tensors."""

import json
from pathlib import Path
import numpy as np


def write_scores(path, results):
    """Compress numeric lists together, without rounding any of the FP32 observations."""
    values = []

    def visit(data):
        if isinstance(data, dict):
            return {k: visit(v) for k, v in data.items()}
        if not isinstance(data, list) or not data:
            raise ValueError("Expected one numeric list per metric")
        kind = "bool" if type(data[0]) is bool else "int" if type(data[0]) is int else "float"
        raw = np.asarray(data, dtype=np.float64)
        x = raw.astype(np.float32)
        if not np.array_equal(raw, x, equal_nan=True) or raw.ndim != 1 or np.isinf(raw).any():
            raise ValueError("Would lose precision in the score table")
        values.append(x)
        return [len(values) - 1, kind]

    layout = visit(results)
    index = json.dumps(layout, separators=(",", ":"), allow_nan=False).encode("utf-8")
    np.savez_compressed(path, index=np.frombuffer(index, dtype=np.uint8), scores=np.stack(values))


def load_scores(path):
    with np.load(path, allow_pickle=False) as arrays:
        layout = json.loads(arrays["index"].tobytes())
        values = arrays["scores"]
    if values.ndim != 2 or values.dtype != np.float32 or np.isinf(values).any():
        raise ValueError("Malformed score table")

    def visit(data):
        if isinstance(data, dict):
            return {k: visit(v) for k, v in data.items()}
        index, kind = data
        row = values[index]
        if kind == "float":
            return (
                row.tolist()
                if np.isfinite(row).all()
                else [float(x) if np.isfinite(x) else None for x in row]
            )
        if kind not in ("int", "bool") or not np.isfinite(row).all():
            raise ValueError("Malformed prediction table")
        return row.astype(int if kind == "int" else bool).tolist()

    return visit(layout)


def read_scores(path):
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    pack = load_scores(path)
    assert list(pack) == info["routes"] and len(set(info["ids"])) == 200
    assert not set(info["ids"]).intersection(info["inputs"].get("excluded", []))
    return info, pack
