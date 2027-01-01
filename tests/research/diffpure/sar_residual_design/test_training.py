import torch
import pytest

from advpur.research.diffpure.sar_residual_design import model as m, training_data as data
from advpur.research.diffpure.sar_residual_design.ablate import choose
from advpur.research.diffpure.sar_residual_design.cohort import select
from advpur.research.diffpure.sar_residual_design.train import Trial, qualifies


def test_stream_covers_all_observed_once_before_padding():
    a, b = [data.epoch_indices(2334, i, 32, 777) for i in (1, 2)]
    assert a.shape == b.shape == (98, 32)
    assert a[:, :24].flatten()[:2334].unique().numel() == 2334
    assert a[:, 24:].unique().numel() == 98 * 8
    assert not torch.equal(a, b)
    assert torch.equal(a, data.epoch_indices(2334, 1, 32, 777))
    with pytest.raises(ValueError):
        data.epoch_indices(10, 1, 3, 1)


def test_normalization_includes_both_fields_and_actual_sampling_weights():
    x = torch.rand(2, 1, 12, 16)
    candidates = [m.describe(x, x ** j, x, 0 * x) for j in range(1, 5)]
    mean, scale = data.standardization([
        dict(observed=candidates[0], clean=candidates[1]), dict(observed=candidates[2], clean=candidates[3])
    ])
    features = torch.cat([candidates[i].features for i in (0, 0, 0, 1, 2, 2, 2, 3)])
    torch.testing.assert_close(mean, features.mean((0, 2, 3)))
    torch.testing.assert_close(scale, features.std((0, 2, 3), correction=0).clamp_min(1e-6))
    assert scale[-2] > 0


@pytest.mark.parametrize("pair", m.PAIRS)
def test_cached_controls_equal_full_path(pair):
    a = torch.rand(2, 1, 16, 16)
    dp, dn = torch.randn_like(a) * 0.02, torch.randn_like(a) * 0.02
    v = m.Paths(dp, dn, a, torch.rand_like(a))
    actual = data.transform(m.from_paths(a, v), a, pair)
    expected = m.from_paths(a, v, pair) if pair != "filter" else m.filtered(a)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_validation_gate_and_trial_names():
    result = dict(accuracy=dict(ci_low=-1.9999), history=[dict(rmse=8.0, ssim=0.53)])
    base = dict(metrics=dict(rmse=10.0, ssim=0.52))
    plan = dict(thresholds=dict(accuracy_difference_pp=-2, ssim_difference=0.0, rmse_reduction=0.2))
    assert qualifies(result, base, plan)
    result["accuracy"]["ci_low"] = -2
    assert not qualifies(result, base, plan)
    rows = [dict(pass_val=1, rmse=12, correct=400), dict(pass_val=1, rmse=11, correct=399),
            dict(pass_val=0, rmse=9, correct=401)]
    assert choose(rows) == rows[1]
    assert choose(rows[2:]) == rows[2]
    assert Trial("dynamic", 100.0).name == "standard_dual_dynamic_100"


def test_evaluation_prefers_unexposed_originals_within_class_only():
    ids = [f"id{i}" for i in range(40)]
    labels = [i // 4 for i in range(40)]
    pool = [i for i in range(40) if i % 4 != 3]
    previous = {ids[i] for i in pool if i % 4 == 0 or labels[i] == 2}
    chosen = select(ids, labels, pool, previous, per_class=2)
    assert len(set(chosen)) == 20 and len(set(chosen) & previous) == 2
    assert not any(ids.index(s) % 4 == 3 for s in chosen)
    assert chosen == select(ids, labels, pool[::-1], previous, per_class=2)
    with pytest.raises(ValueError):
        select(ids, labels, pool, previous | {"id3"}, per_class=2)
