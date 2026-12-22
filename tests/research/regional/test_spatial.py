import pytest
import torch

from advpur.research.regional import EPS
from advpur.research.regional.spatial import SpatialEvidence, average_contrast


def test_independent_spatial_evidence():
    torch.manual_seed(19)
    net = SpatialEvidence().eval()
    x = torch.rand(3, 1, 128, 128, requires_grad=True)
    maps = net(x)
    assert set(maps) == {"amplitude", "support", "scatter"}
    first = net(x[:1])
    for name, v in maps.items():
        size = 128 if name == "scatter" else 16
        assert v.shape == (3, 1, size, size)
        assert v.isfinite().all() and v.min() >= 0 and v.max() <= 1
        torch.testing.assert_close(first[name], v[:1])
        grad = torch.autograd.grad(v[0].sum(), x, retain_graph=True)[0]
        assert grad.isfinite().all() and grad[0].abs().sum() > 0
        assert not grad[1:].count_nonzero()
    maps["scatter"].mean().backward()
    assert all(p.grad is None for p in net.contamination.parameters())
    with pytest.raises(ValueError):
        net(torch.rand(2, 3, 128, 128))


def test_contrast_margin_only_rewards_bright_excursions():
    x = torch.full((2, 1, 16, 16), 0.4)
    x[0, 0, 8, 8] += 1.9 * EPS
    x[1, 0, 8, 8] = 1.0
    response = average_contrast(x)
    assert response[0].max() == 0
    assert response[1, 0, 8, 8] > 0.5
    assert response.count_nonzero() == 1


def test_structure_controls_and_differentiability():
    from advpur.research.regional.protection import LOCATIONS, MODES, Corrections

    g = torch.Generator().manual_seed(11)
    x = torch.rand((2, 1, 128, 128), generator=g, requires_grad=True)
    z = torch.rand(x.shape, generator=g, requires_grad=True)
    s = torch.rand(x.shape, generator=g, requires_grad=True)
    a = torch.rand((2, 1, 16, 16), generator=g, requires_grad=True)
    c = Corrections(x, z, {"scatter": s, "support": a})
    for mode in MODES:
        base, w = c.apply(mode, 4, 0.5)
        for loc in LOCATIONS:
            result, weight = c.apply(mode, 4, 0.5, location=loc)
            assert result.min() >= 0 and result.max() <= 1 and result.isfinite().all()
            if loc == "shift":
                torch.testing.assert_close(w.roll((64, 64), (-2, -1)), weight)
            if loc == "mean":
                torch.testing.assert_close(w.mean((2, 3)), weight.mean((2, 3)))
            if loc == "rms":
                change = c.correction(mode)
                torch.testing.assert_close(
                    (change * w).square().mean((2, 3)),
                    (change * weight).square().mean((2, 3)),
                )
    for grad in torch.autograd.grad(base.square().mean(), (x, z, s, a)):
        assert grad.abs().max() > 0 and grad.isfinite().all()
    torch.testing.assert_close(
        c.apply("joint_pixel", 1, 1, a_mode="none")[0], c.apply("pixel", 1, 1)[0]
    )
    torch.testing.assert_close(
        c.apply("joint_detail", 1, 1, a_mode="full")[0],
        c.apply("high_interval", 1, 1)[0],
    )
    with pytest.raises(ValueError):
        c.apply("pixel", 1, 1.2)


def test_protection_limits():
    from advpur.research.regional.protection import Corrections

    x = torch.rand(2, 1, 128, 128)
    z = torch.rand_like(x)
    c = Corrections(
        x, z, {"scatter": torch.ones_like(x), "support": torch.ones_like(x)}
    )
    torch.testing.assert_close(c.apply("pixel", 1, 1)[0], x)
    torch.testing.assert_close(c.apply("interval", 1, 0)[0], z)
    interval = c.apply("interval", 1, 1)[0]
    assert (interval - x).abs().max() <= EPS + 1e-6
    equal = Corrections(x, x, {"scatter": x, "support": x})
    torch.testing.assert_close(equal.apply("interval", 1, 1, location="rms")[0], x)
