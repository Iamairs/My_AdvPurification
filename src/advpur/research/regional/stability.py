"""Paired stability diagnostics for stochastic purification, grouped by chip."""

import itertools

import numpy as np
import pandas as pd


def draws_by_image(values):
    """values[i,s,v] indicates correct classification for chip i, draw s and input v."""
    a = np.asarray(values)
    if (
        a.ndim != 3
        or a.shape[0] == 0
        or a.shape[1:] != (3, 3)
        or not np.isin(a, [0, 1]).all()
    ):
        raise ValueError("Expected binary [images, three seeds, three views]")
    a = a.astype(bool)
    joint = a.all(axis=2)
    independent = np.stack(
        [
            a[:, order, np.arange(3)].all(axis=1)
            for order in itertools.permutations(range(3))
        ],
        axis=1,
    )
    # Six permutations reuse the same nine observations per chip. They cannot
    # be treated as six samples when constructing uncertainty intervals.
    return {
        "shared": joint.mean(axis=1),
        "distinct": independent.mean(axis=1),
        "always": joint.all(axis=1).astype(float),
        "sometimes": (joint.any(axis=1) & ~joint.all(axis=1)).astype(float),
        "never": (~joint.any(axis=1)).astype(float),
    }


def repeated_comparison(a, b):
    """A histogram of recurrent paired flips. Each chip contributes once to each view."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (3, 3):
        raise ValueError("Expected aligned observations")
    out = []

    def stacked(x):
        val = x.astype(np.int8)
        if not np.isin(x, [0, 1]).all():
            raise ValueError("Nonbinary outcomes")
        return np.concatenate((val, val.min(axis=2, keepdims=True)), axis=2)

    delta = stacked(a) - stacked(b)
    for k in range(delta.shape[2]):
        wins = (delta[:, :, k] > 0).sum(axis=1)
        losses = (delta[:, :, k] < 0).sum(axis=1)
        table = np.zeros((4, 4), dtype=np.int64)
        np.add.at(table, (wins, losses), 1)
        out.append(table)
    return np.stack(out)


def aligned(frame, meta):
    """Deterministic row alignment even when CSVs are concatenated in another order."""
    keys = ["sample", "seed", "view"]
    grid = pd.MultiIndex.from_product(
        [meta["ids"], meta["seeds"], meta["views"]], names=keys
    )
    if not grid.is_unique or len(meta["seeds"]) != 3 or len(meta["views"]) != 3:
        raise ValueError("Invalid three-draw protocol")
    columns = frame.pivot(index=keys, columns="method", values="correct")
    if (
        len(columns) != len(grid)
        or set(columns.columns) != set(meta["methods"])
        or len(grid.difference(columns.index))
    ):
        raise ValueError("Incomplete study")
    columns = columns.reindex(grid)
    if not columns.isin([0, 1]).all().all():
        raise ValueError("Missing or invalid observations")
    return {k: columns[k].to_numpy().reshape(-1, 3, 3) for k in meta["methods"]}
