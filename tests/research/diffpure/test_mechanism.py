import pytest
import torch
from advpur.research.diffpure.paired_displacement import mechanism as m, mechanism_controls as c


def data():
    rng = torch.Generator().manual_seed(613)
    return torch.rand(3, 2, 1, 13, 16, generator=rng)


def test_overlap_equals_average_of_full_window_projections():
    x, p, n = data().double()
    mu, v = m.target(p, n)
    out = m.closest(x, mu, v)
    for i, j in [(0, 0), (6, 7), (12, 15)]:
        expected = []
        for r in range(max(i - 2, 0), min(i + 3, 13)):
            for col in range(max(j - 2, 0), min(j + 3, 16)):
                block = x[..., max(r - 2, 0) : r + 3, max(col - 2, 0) : col + 3]
                std, mean = torch.std_mean(block, dim=(-2, -1), correction=0)
                expected.append(mu[..., r, col] + (x[..., i, j] - mean) / std * v[..., r, col].sqrt())
        torch.testing.assert_close(out[..., i, j], torch.stack(expected).mean(0).clamp(0, 1))


def test_flat_finite_gradient_and_local_invariance():
    x, p, n = data()
    x.requires_grad_()
    mu, v = m.target(p, n)
    out = m.closest(x, mu, v)
    torch.testing.assert_close(out, m.closest(0.75 * x + 0.02, *m.target(n, p)), rtol=1.0e-4, atol=2.0e-5)
    assert torch.isfinite(torch.autograd.grad(out.sum(), x)[0]).all()
    const = torch.zeros_like(x, requires_grad=True)
    y = m.closest(const, mu, v)
    assert torch.isfinite(torch.autograd.grad(y.sum(), const)[0]).all()
    assert y.min() >= 0 and y.max() <= 1


def test_clipped_per_image_endpoint_match():
    x, p, n = data()
    d = p - x
    target = (x + d * torch.tensor([0.15, 1.8]).view(2, 1, 1, 1)).clamp(0, 1)
    result = c.matched_end(x, d, target)
    torch.testing.assert_close(result, target, atol=1.0e-6, rtol=1.0e-5)


def test_cosine_and_fraction_are_not_interchangeable():
    a, x, _ = data()
    v = 0.25 * (x - a)
    out = c.metrics(v, torch.zeros_like(v), a, x)
    torch.testing.assert_close(out["cos"], torch.ones_like(out["cos"]))
    torch.testing.assert_close(out["fraction"], torch.full_like(out["cos"], 0.25))
    with pytest.raises(ValueError):
        c.metrics(v, v, x, x)


def test_antithetic_swap_preserves_fused_image():
    a, p, n = data()
    torch.testing.assert_close(m.closest(a, *m.target(p, n)), m.closest(a, *m.target(n, p)))
    torch.testing.assert_close(
        m.target(p, n)[1], 0.5 * (m.moments(p)[1] + m.moments(n)[1]), atol=1.0e-6, rtol=1.0e-5
    )


def test_shrink_and_bounded_stay_in_domain():
    a, p, n = data()
    v = dict(raw=a, wide=p, other=n, dp=p - a, dn=n - a)
    b = m.bounded(v)
    y = m.shrink(p, n)
    assert (b - a).abs().max() <= 12 / 255 + 1.0e-6
    assert b.min() >= 0 and b.max() <= 1 and y.min() >= 0 and y.max() <= 1
    torch.testing.assert_close(m.shrink(p, p), p, atol=2.0e-6, rtol=0.0)
