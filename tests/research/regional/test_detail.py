import pytest
import torch

from advpur.research.regional.detail import (
    DetailPurifier,
    enhance,
    matched_detail,
    weights,
)


def test_clipping_and_gain_matching():
    torch.manual_seed(712)
    x = torch.rand(3, 1, 32, 32)
    x[0] *= 0
    x[1, :, :, ::3] = 1
    x.requires_grad_(True)
    s = torch.rand_like(x, requires_grad=True)
    a = torch.rand(3, 1, 5, 5, requires_grad=True)
    w = weights(x, {"scatter": s, "support": a}, torch.zeros_like(a))
    v = enhance(x, None)
    at = (v - x).square().sum((1, 2, 3))
    for key, weight in w.items():
        y = enhance(x, weight)
        assert (y >= 0).all() and (y <= 1).all()
        torch.testing.assert_close(
            (y - x).square().sum((1, 2, 3)), at, atol=2.0e-6, rtol=2.0e-5
        )
        if key == "joint":
            for g in torch.autograd.grad(y.square().sum(), (x, s, a)):
                assert g.isfinite().all() and g.abs().max() > 0
    torch.testing.assert_close(enhance(x, w["scatter"]), enhance(x, w["mean_a"]))
    with pytest.raises(ValueError):
        matched_detail(x, x, x[:1])


def test_visible_change_gradcheck_and_single_image_independence():
    torch.manual_seed(671)
    x = torch.rand(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
    d = (torch.rand_like(x) - 0.5).requires_grad_(True)
    w = (torch.rand_like(x) + 0.3).requires_grad_(True)
    assert torch.autograd.gradcheck(matched_detail, (x, d, w))

    class Evidence(torch.nn.Module):
        def forward(self, z):
            return {"scatter": z / 2, "support": z.sigmoid()}

    model = DetailPurifier(torch.nn.Identity(), Evidence())
    torch.testing.assert_close(model(x), torch.cat([model(t) for t in x.split(1)]))
    g = torch.autograd.grad(model(x).square().mean(), x)[0]
    assert g.isfinite().all() and g.abs().max() > 0
    with pytest.raises(ValueError):
        DetailPurifier(torch.nn.Identity(), Evidence(), layout="focus")


def test_control_matches_the_spread_before_scatter_and_tolerates_constant_inputs():
    from advpur.research.regional.detail import DIMS, equal_spread

    torch.manual_seed(97)
    x = torch.rand(4, 1, 17, 18) + 0.5
    x[0] = 1
    y = torch.rand_like(x) + 1
    y[1] = 1.4
    v, w = equal_spread(x, y)
    assert (v > 0.04999).all() and (w > 0.04999).all()
    torch.testing.assert_close(v.mean(DIMS), torch.ones(4))
    torch.testing.assert_close(w.mean(DIMS), torch.ones(4))
    torch.testing.assert_close(v.std(DIMS), w.std(DIMS))
    assert v[0].std() == 0 and w[1].std() == 0
