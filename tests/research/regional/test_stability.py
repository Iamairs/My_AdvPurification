import numpy as np
import pandas as pd
import pytest

from advpur.research.regional.stability import (
    aligned,
    draws_by_image,
    repeated_comparison,
)


def test_separate_common_and_independent_draws():
    a = np.stack([np.eye(3), np.ones((3, 3)), np.zeros((3, 3))])
    result = draws_by_image(a)
    np.testing.assert_allclose(result["shared"], [0, 1, 0])
    np.testing.assert_allclose(result["distinct"], [1 / 6, 1, 0])
    np.testing.assert_allclose(result["never"], [1, 0, 1])
    b = np.zeros_like(a)
    b[0, 0, :] = 1
    b[2] = 1
    r = draws_by_image(b)
    np.testing.assert_allclose(r["shared"], [1 / 3, 0, 1])
    np.testing.assert_allclose(r["distinct"], [0, 0, 1])
    tab = repeated_comparison(a, b)
    assert tab.shape == (4, 4, 4)
    assert tab[3, 0, 1] == tab[3, 3, 0] == tab[3, 0, 3] == 1
    assert tab[1, 1, 1] == 1
    np.testing.assert_array_equal(tab.sum((1, 2)), 3)
    with pytest.raises(ValueError):
        draws_by_image(a + 1)


def test_stability_realign_ids_and_fail_closed():
    meta = {
        "ids": ["s1", "s2"],
        "seeds": [2, 1, 3],
        "views": ["x", "y", "z"],
        "methods": ["u", "a"],
    }
    df = pd.MultiIndex.from_product(
        meta.values(), names=["sample", "seed", "view", "method"]
    ).to_frame(index=False)
    df["correct"] = (df.seed == 2).astype(int)
    result = aligned(df.sample(frac=1, random_state=9), meta)
    np.testing.assert_array_equal(result["a"][:, 0, :], 1)
    np.testing.assert_array_equal(result["u"][:, 1:, :], 0)
    with pytest.raises(ValueError):
        aligned(df.iloc[1:], meta)
