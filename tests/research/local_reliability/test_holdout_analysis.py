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
