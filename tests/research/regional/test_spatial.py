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


def test_texture_energy_and_separable_pooling():
    from advpur.research.regional.spatial import average
    from advpur.research.regional.texture import TextureAdjustment, pool

    rng = torch.Generator().manual_seed(851)
    z = 0.3 + 0.4 * torch.rand((2, 1, 128, 128), generator=rng)
    for w in [5, 9, 17, 33, 65]:
        torch.testing.assert_close(pool(z, w), average(z, w), rtol=3e-5, atol=1e-6)
    x = z.detach().clone().requires_grad_()
    clean = 0.4 + 0.2 * torch.rand(z.shape, generator=rng)
    correction = TextureAdjustment(
        x, clean, {"scatter": x, "support": x[:, :, ::8, ::8]}
    )
    rule = {"mode": "match", "highpass": 5, "width": 17, "strength": 0.2}
    v = correction.apply(rule=rule)
    a = correction.apply(rule=rule, layout="joint")
    torch.testing.assert_close(
        (v - clean).square().mean((2, 3)),
        (a - clean).square().mean((2, 3)),
        rtol=1e-5,
        atol=1e-10,
    )
    gradient = torch.autograd.grad(a.square().mean(), x)[0]
    assert gradient.abs().sum() > 0 and gradient.isfinite().all()
    torch.testing.assert_close(correction.apply(rule={}), clean)
    with pytest.raises(ValueError):
        pool(x, 8)


def test_heterogeneous_release_budget_and_direction():
    from advpur.research.regional.heterogeneous import allocations, center
    from advpur.research.regional.policies import times

    x = torch.rand(3, 1, 128, 128, requires_grad=True)
    a = torch.rand(3, 1, 16, 16, requires_grad=True)
    h = torch.rand(3, 1, 16, 16, requires_grad=True)
    maps = {"scatter": x, "support": a}
    fields, extras = allocations(h, maps)
    assert len(fields) == 8
    g = torch.tensor([0.08, 0.45, 0.98]).reshape(-1, 1, 1, 1)
    for w in fields.values():
        assert w.abs().max() <= 1 + 1e-6
        t = times(g, w, 150, 240, floor=90)
        torch.testing.assert_close(t.mean((2, 3), keepdim=True), 90 + 60 * g)
    torch.testing.assert_close(
        fields["shifted"], fields["combined"].roll((64, 64), (-2, -1))
    )
    assert center(torch.full_like(x, 0.000004)).abs().max() < 1e-10
    for grad in torch.autograd.grad(fields["conditioned"].square().mean(), (x, a, h)):
        assert grad.abs().max() > 0 and grad.isfinite().all()
    assert extras["mixed"].min() >= 0 and extras["mixed"].max() <= 1
    fields, _ = allocations(h, {"scatter": torch.zeros_like(x), "support": a})
    torch.testing.assert_close(fields["local"], fields["combined"])
    with pytest.raises(ValueError):
        allocations(h, maps, 1.1)


def test_zone_area_and_budget():
    from advpur.research.regional.zones import circle_sum, zone_maps

    x = torch.full((1, 1, 128, 128), 0.45)
    x[:, :, 12:32, 12:32] = 0.18
    s = torch.zeros_like(x)
    s[:, :, 70, 80] = 1
    s.requires_grad_()
    x.requires_grad_()
    maps = {"scatter": s, "support": x[:, :, ::8, ::8]}
    sums = circle_sum(s, 16)
    assert sums.sum() == 797
    fields, scores = zone_maps(x, maps)
    assert scores["zone"][0, 0, 75, 80] > 0.2 and scores["zone"][0, 0, 15, 15] > 0.8
    assert scores["zone"][0, 0, 110, 110] < 0.01
    torch.testing.assert_close(
        fields["zone_shift"], fields["zone"].roll((64, 64), (-2, -1))
    )
    for w in fields.values():
        assert w.abs().max() <= 1 and w.mean().abs() <= 1e-5
    grad = torch.autograd.grad(fields["zone"].square().mean(), (x, s))
    assert all(item.abs().max() > 0 and item.isfinite().all() for item in grad)
