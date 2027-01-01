"""Paired summaries. Resample original chips within classes, never individual attacks."""

import numpy as np


def intervals(values, labels, seed, draws=10000):
    """Rows are independent originals. Columns are paired differences per chip."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    if values.ndim != 2 or len(values) != len(labels) or not len(labels):
        raise ValueError("One row per original required")
    rng = np.random.default_rng(seed)
    totals = np.zeros((draws, values.shape[1]), dtype=np.float64)
    for cls in np.unique(labels):
        group = values[labels == cls]
        counts = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=draws)
        totals += counts @ group
    return np.quantile(totals / len(labels), [0.025, 0.975], axis=0)
