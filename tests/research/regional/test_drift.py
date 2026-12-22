import pytest
import torch
from torch.nn import functional as F

from advpur.research.regional.drift import (
    FeatureDrift,
    Moments,
    as_rows,
    drift_layouts,
    normalize,
    relative_error,
)


def test_closed_form_predictions_and_statistics_are_batched():
    torch.manual_seed(123)
    x = torch.rand(6, 4, 6, 6)
    z = (x + torch.rand_like(x) * 0.2).clamp(0, 1)
    clean = Moments(4, "cpu")
    mix = Moments(4, "cpu")
    for a, b in zip(x.split(2), z.split(2), strict=True):
        clean.add(a, a)
        mix.add(a, a)
        mix.add(b, a)
    p = mix.solve(0.01)
    obs = torch.cat((x, z))
    truth = x.repeat(2, 1, 1, 1)
    a = as_rows(normalize(obs)).double()
    a = (a - a.mean(0)) / a.std(0, correction=0)
    b = as_rows(
        torch.cat([F.normalize(truth, dim=1), relative_error(obs, truth)], 1)
    ).double()
    ref = torch.linalg.solve(
        a.T @ a + len(a) * 0.01 * torch.eye(5, dtype=a.dtype), a.T @ (b - b.mean(0))
    )
    torch.testing.assert_close(p["weight"], ref.float(), atol=3e-5, rtol=3e-5)
    model = FeatureDrift((4,))
    model.heads[0].fit(mix, clean, 0.01)
    z.requires_grad_(True)
    pred = model([z])
    single = model([z[:1]])
    for k, v in pred.items():
        assert v.shape == (6, 1, 16, 16) and torch.isfinite(v).all()
        torch.testing.assert_close(v[:1], single[k])
    sum(v.sum() for v in pred.values()).backward()
    assert z.grad.isfinite().all() and z.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        Moments(3, "cpu").solve(0.1)


def test_bounded_drift_and_shifted_fields():
    a, b = torch.randn(2, 7, 16, 16), torch.randn(2, 7, 16, 16)
    e = relative_error(a, b)
    assert e.min() >= 0 and e.max() <= 1
    assert (relative_error(a, a) == 0).all()
    w = drift_layouts(torch.rand_like(e), e, torch.rand(2, 1, 128, 128))
    for f in w.values():
        assert f.mean((2, 3)).abs().max() < 1e-5 and f.abs().max() <= 1
    torch.testing.assert_close(w["drift"].roll((64, 64), (-2, -1)), w["drift_shift"])
