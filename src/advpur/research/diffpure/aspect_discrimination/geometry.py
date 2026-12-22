"""Training-only neighbor selection from Phoenix directions on a circle."""
from __future__ import annotations

import numpy as np
import torch


def distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def neighbors(records):
    """Lists align with the training arrays. No fallback to validation or test chips."""
    if not records or any(r["split"] != "train" for r in records):
        raise ValueError("Expected exclusively train records")
    if len(set(r["sample"] for r in records)) != len(records):
        raise ValueError("Repeated sample")
    angles = np.asarray([float(r["az"]) for r in records])
    if not np.isfinite(angles).all():
        raise ValueError("Missing azimuth")
    labels = np.asarray([int(r["label"]) for r in records])
    serial = np.asarray([r["serial"] for r in records])
    scene = np.asarray([r["scene"] for r in records])
    depression = np.asarray([float(r["depression"]) for r in records])
    near, same, across, aligned = [], [], [], []
    for i in range(len(records)):
        d = distance(angles[i], angles)
        same_scan = (scene != scene[i]) & (depression == depression[i])
        pos = same_scan & (labels == labels[i]) & (serial == serial[i]) & (d >= .05)
        neg = same_scan & (labels != labels[i])
        near.append(np.flatnonzero(pos & (d <= 5)))
        same.append(np.flatnonzero(pos))
        across.append(np.flatnonzero(neg))
        aligned.append(np.flatnonzero(neg & (d <= 5)))
    return dict(near=near, same=same, across=across, aligned=aligned)


def pair_choices(groups, clean_embeddings, epochs, seed):
    """Match hard-negative mining budget for aligned and unrestricted candidates."""
    rng = np.random.default_rng(seed)
    n = len(groups["near"])
    if clean_embeddings.shape[0] != n:
        raise ValueError("Training geometry and embeddings disagree")
    f = clean_embeddings / np.maximum(np.linalg.norm(clean_embeddings, axis=1, keepdims=True), 1e-12)
    # Keep the dense BLAS call in the same runtime as the teacher on Windows.
    tensor = torch.from_numpy(f)
    similarities = (tensor @ tensor.T).numpy()
    out = {name: np.zeros((epochs, n), np.int64) for name in groups}
    out["valid"] = np.zeros(n, bool)
    for i in range(n):
        if not all(len(pool[i]) for pool in groups.values()):
            continue
        out["valid"][i] = True
        for name in ("near", "same"):
            out[name][:, i] = rng.choice(groups[name][i], size=epochs)
        for name in ("across", "aligned"):
            # Hardest of eight sampled alternatives, using the same fixed teacher.
            candidates = rng.choice(groups[name][i], size=(epochs,8))
            best = similarities[i, candidates].argmax(1)
            out[name][:, i] = candidates[np.arange(epochs),best]
    return out
