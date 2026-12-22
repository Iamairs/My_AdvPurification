import pytest
import torch

from advpur.research.regional.context import (
    center_mask,
    corner_mask,
    describe,
    donors,
    fit,
    patches,
    predict,
)


def test_equal_area_disjoint_and_standardized():
    torch.manual_seed(981)
    x = 0.8 * torch.rand(2, 1, 128, 128)
    p = patches(x, 24)
    assert p["corner"].shape == p["center"].shape == (2, 4, 24, 24)
    idx = patches(torch.arange(128 * 128).reshape(1, 1, 128, 128), 24)
    assert not torch.isin(idx["corner"], idx["center"]).any()
    a = describe(p["corner"])
    b = describe(0.7 * p["corner"] + 0.08)
    assert a["full"].shape == (2, 34)
    torch.testing.assert_close(
        a["standardized"], b["standardized"], rtol=2e-5, atol=2e-5
    )
    assert not torch.equal(a["levels"], b["levels"])
    assert describe(torch.zeros_like(p["corner"]))["full"].isfinite().all()
    with pytest.raises(ValueError):
        patches(x, 42)


def test_label_probe_and_azimuth_controls():
    y = torch.tensor([0, 0, 1, 1, 1])
    theta = torch.tensor([359.0, 151.0, 1.0, 124.0, 322.0])
    indices = donors(y, theta)
    assert indices.shape == (5, 2)
    assert indices[0].tolist() == [1, 2]
    assert indices[1, 1] == 3
    assert (indices != torch.arange(5)[:, None]).all()
    assert y[indices].equal(torch.tensor([[0, 1]] * 5))
    x = torch.randn(5, 1, 128, 128)
    for m in [center_mask(x, 36, 6), corner_mask(x, 24, 6)]:
        assert m.min() == 0 and m.max() == 1
        assert m[64, 64] == 1 and m[0, 0] == 0
        torch.testing.assert_close(m, m.flip((-1, -2)))
        torch.testing.assert_close(x, torch.lerp(x, x, m))
    f = torch.nn.functional.one_hot(y, 2).float()
    params = fit(f, y, 0.005)
    assert predict(f, params).equal(y)
