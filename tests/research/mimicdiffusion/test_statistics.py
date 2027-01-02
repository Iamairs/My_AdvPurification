import numpy as np
import pytest

from advpur.research.mimicdiffusion import statistics as s


def test_strata_are_preserved_and_views_stay_paired():
    labels = np.repeat(np.arange(10), 20)
    counts = s.bootstrap(labels, 31, 500)
    np.testing.assert_equal(counts.reshape(-1, 10, 20).sum(2), 20)
    bump = (np.arange(200) % 3).astype(float)
    v = np.stack([bump, 1-bump, np.full_like(bump, -1.)])
    assert s.interval(counts, v) == dict(mean=0., low=0., high=0.)
    a, b = v > 0, v <= 0
    ab, ba = s.paired(counts, a, b), s.paired(counts, b, a)
    assert ab["gain"] == ba["loss"]
    assert ab["low"] == pytest.approx(-ba["high"])
    assert ab["delta_pp"] == pytest.approx(100*(ab["gain"]-ab["loss"])/600)


def test_wrong_clean_is_excluded_even_when_repaired():
    values = np.array([[1, 1, 0, 1], [1, 1, 1, 0], [0, 0, 1, 0], [1, 0, 1, 1]], dtype=bool)
    actual, clean, received, better = [v[None] for v in values]
    out = s.outcomes(actual, clean, received, better)
    assert out["eligible"] == out["recovered"] == 2
    assert out["joint"] == 1 and out["rescued"] == out["lost"] == 1
    assert out["correct"] == out["original"] - out["lost"] + out["rescued"]
    with pytest.raises(ValueError):
        s.outcomes(actual, clean, received, better[0])


def test_bad_cluster_input():
    with pytest.raises(ValueError):
        s.bootstrap([], 10, 200)
    counts = s.bootstrap([0, 1], 1, 3)
    with pytest.raises(ValueError):
        s.interval(counts, [[1, 3, 4]])
    with pytest.raises(ValueError):
        s.interval(counts, [[np.nan, 1]])
