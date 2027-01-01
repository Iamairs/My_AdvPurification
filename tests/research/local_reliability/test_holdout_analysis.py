"""只使用小型合成矩阵核对重采样和同配额对照。"""
from itertools import combinations

import numpy as np
import pytest

from scripts.research.local_reliability.adaptive import analyze as study


def test_resample_whole_chips_with_equal_class_counts():
    labels = np.array([1, 0, 1, 0, 0, 1])
    weights = study.samples(labels, n=100)
    assert weights.shape == (100, 6)
    for c in (1, 0):
        np.testing.assert_allclose(weights[:, labels == c].sum(1), .5)
    # 若两种攻击在同一原片上的差值相反，联合区间应精确为零。
    first = np.arange(6*len(study.MEASURES)).reshape((6, -1))
    aggregated = np.stack([first, -first]).mean(0)
    assert not any(study.effects(aggregated, weights).values())


def test_allocation_matches_exact_enumeration():
    low = np.array([0, 1, 1, 0, 1, 1])
    high = np.array([1, 0, 1, 0, 0, 1])
    mask = np.array([True, False, False, True, False, False])
    diff = high-low
    possible = []
    for selected in combinations(range(len(mask)), mask.sum()):
        possible.append(low.sum() + diff[list(selected)].sum())
    assert np.mean(possible) == pytest.approx((low+mask.mean()*diff).sum())
    assert study.gain_auc(diff > 0, mask) == pytest.approx(.9)
    assert study.gain_auc(diff > 1, mask) == ""

def test_error_decomposition_keeps_cross_term_and_bright_ties():
    from scripts.research.local_reliability.adaptive import decomposition as dec

    x = np.full((2, 1, 10, 10), .4)
    x[:, :, 1, :2] = .8
    raw = dec.geometry(x, x+.05, x, x+.05)
    np.testing.assert_allclose(raw["bright"], .02)
    np.testing.assert_allclose(raw["dot"], raw["input_mse"])
    # 完全抵消时，净化干净图已经产生的变化量与输入变化引起的响应相反。
    result = dec.geometry(x, x+.05, x+.1, x)
    np.testing.assert_allclose(result["mse"], 0)
    np.testing.assert_allclose(result["response_mse"], result["clean_mse"])
    np.testing.assert_allclose(result["interaction"], -2*result["clean_mse"])
    with pytest.raises(ValueError):
        dec.geometry(x, x+.5, x, x)

def test_integral_image_matches_unpadded_window_errors():
    from scripts.research.local_reliability.adaptive import decomposition as dec

    rng = np.random.default_rng(724)
    x, y = rng.random((2, 3, 1, 7, 7))
    result = dec.scale_errors(x, y, (1, 3, 7))
    for power, key in enumerate(dec.FIELDS, 1):
        for width in (1, 3, 7):
            delta = y**power-x**power
            windows = np.lib.stride_tricks.sliding_window_view(delta, (width, width), axis=(-2, -1))
            avg = windows.mean((-1, -2))*255
            expected = np.sqrt(np.mean(avg**2, (1, 2, 3)))
            np.testing.assert_allclose(result[f"{key}_{width}"], expected)
    with pytest.raises(ValueError):
        dec.scale_errors(x, y, (8,))
