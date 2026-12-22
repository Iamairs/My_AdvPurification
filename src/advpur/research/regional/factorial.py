"""Within-image comparisons for pairs of binary interventions."""

import numpy as np
import pandas as pd


def paired_cells(frame, cells, views, seeds, samples):
    """Return per-ID seed averages *after* intersecting predictions across views.

    Ordering is neither factor, first, second, both. Treating seeds as separate
    IDs, or intersecting their averaged labels, changes the estimand.
    """
    if len(cells) != 4 or len(set(cells)) != 4:
        raise ValueError("Need four distinct cells")
    ordered = [cells, samples, seeds, views]
    index = pd.MultiIndex.from_product(
        ordered, names=["method", "sample", "seed", "view"]
    )
    sub = frame[frame.method.isin(cells)].set_index(index.names)
    if (
        not index.is_unique
        or not sub.index.is_unique
        or len(index) != len(sub)
        or len(index.difference(sub.index))
        or sub.groupby(level="sample").label.nunique().ne(1).any()
        or not np.isfinite(sub[["label", "pred", "asc_cos"]]).all().all()
    ):
        raise ValueError("Inconsistent paired cells")
    sub = sub.loc[index]
    shape = tuple(map(len, ordered))
    ok = (sub.label.to_numpy() == sub.pred.to_numpy()).reshape(shape)
    cos = sub.asc_cos.to_numpy().reshape(shape)
    per_seed = np.concatenate([ok * 100, ok.all(-1, keepdims=True) * 100, cos], axis=-1)
    names = [*views, "all", *[f"asc_{v}" for v in views]]
    return names, per_seed


def effects(x):
    if x.shape[0] != 4 or not np.isfinite(x).all():
        raise ValueError("Invalid factorial observations")
    base, first, second, both = x
    return {
        "first_only": first - base,
        "second_only": second - base,
        "first_given_second": both - second,
        "second_given_first": both - first,
        "both": both - base,
        "interaction": (both - second) - (first - base),
    }
