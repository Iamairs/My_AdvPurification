import pytest
import torch

from advpur.research.diffpure.paired_displacement import cifar_refine as f, cifar_readers as cr


def batch():
    gen = torch.Generator().manual_seed(7)
    a, z, p, n, mid, b, plus, minus = torch.rand(8, 3, 3, 32, 32, generator=gen)
    return a, z, p, n, mid, dict(anchor=b, plus=plus, minus=minus)


@pytest.mark.parametrize("name", f.METHODS)
def test_exchange_and_independence(name):
    a, z, p, n, mid, b = batch()

    def apply(x, t, left, right, u, obs):
        return f.combine(x, f.parts(x, t, left, right, u, obs, 0.17), name)

    out = apply(a, z, p, n, mid, b)
    rev = apply(a, -z, n, p, mid, dict(b, plus=b["minus"], minus=b["plus"]))
    torch.testing.assert_close(out, rev)
    one = apply(a[:1], z[:1], p[:1], n[:1], mid[:1], {k: v[:1] for k, v in b.items()})
    torch.testing.assert_close(out[:1], one)
    assert out.shape == a.shape and 0 <= out.min() <= out.max() <= 1


@pytest.mark.parametrize("name", f.METHODS)
def test_gradients_and_constant(name):
    a, z, p, n, mid, b = batch()
    p.requires_grad_()
    out = f.combine(a, f.parts(a, z, p, n, mid, b, 0.17), name)
    grad = torch.autograd.grad(out.square().mean(), p)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    x = torch.full_like(a, 0.5, requires_grad=True)
    s = f.parts(x, z, x, x, x, {k: x for k in b}, 0.17)
    same = f.combine(x, s, name)
    torch.testing.assert_close(same, x)
    assert torch.autograd.grad(same.mean(), x)[0].isfinite().all()


def test_direction_proportional():
    _, z, *_ = batch()
    z = torch.where(z < 0.5, -1.0, 1.0)
    alpha = f.coefficient(z, 0.2 * z, 0.04 * z, 0.20)
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.25))
    assert not f.coefficient(z, -z, 0 * z, 0.20).any()
    assert f.coefficient(z, 5 * z, 0 * z, 0.20).max() <= 0.5


def test_unit_regression():
    x = batch()[0].double()
    aligned = f.unit(2 * x + 1, x)
    torch.testing.assert_close(aligned, torch.zeros_like(x), rtol=0.0, atol=1.0e-8)
    flat = torch.ones_like(x)
    torch.testing.assert_close(f.unit(flat), 0 * x)


def test_interface_validation():
    class Pur:
        noise_steps = 100

    with pytest.raises(ValueError):
        f.purify(Pur(), torch.zeros(1, 1, 32, 32), "middle")
    with pytest.raises(ValueError):
        f.purify(Pur(), torch.zeros(1, 3, 32, 32), "unknown")
    with pytest.raises(ValueError):
        f.purify(Pur(), torch.zeros(1, 3, 32, 32), "variance", torch.zeros(1, 1, 32, 32))
    with pytest.raises(ValueError):
        cr.build("unknown")


def test_clustered_probability_and_adjustment(monkeypatch):
    from pathlib import Path
    import itertools
    import numpy as np

    path = Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement"
    monkeypatch.syspath_prepend(str(path))
    import cifar_refine_report as report

    d = np.array([-2, 1, 1, 2, 0, 2])
    expected = np.mean(
        [abs(np.dot(row, d)) >= abs(d.sum()) for row in itertools.product([-1, 1], repeat=len(d))]
    )
    assert report.exact_p(d) == expected
    np.testing.assert_allclose(report.holm([0.03, 0.04, 0.01]), [0.06, 0.06, 0.03])
