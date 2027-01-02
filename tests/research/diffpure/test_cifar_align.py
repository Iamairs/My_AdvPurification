import pytest
import torch

from advpur.research.diffpure.paired_displacement import cifar_align as local


def test_regression_matches_direct_solution_on_corner_and_centre():
    gen = torch.Generator().manual_seed(7)
    pred, ref, q = torch.rand(3, 2, 3, 7, 9, dtype=torch.float64, generator=gen)
    offset, contrast = local.correction(q, ref, pred)
    for i, j in [(0, 0), (2, 3), (6, 8)]:

        def region(x):
            return x[:, :, max(0, i - 1) : i + 2, max(0, j - 1) : j + 2].flatten(2)

        p = region(pred)
        e = region(ref) - p
        centered = p - p.mean(2, keepdim=True)
        cross = (centered * e).mean((1, 2))
        slope = (cross / (centered.square().mean((1, 2)) + local.RIDGE)).clamp(-0.5, 0.5)
        torch.testing.assert_close(offset[:, :, i, j], e.mean(2))
        torch.testing.assert_close(
            contrast[:, :, i, j], slope[:, None] * (q[:, :, i, j] - region(q).mean(2))
        )


def test_same_reference_and_colour_offsets():
    gen = torch.Generator().manual_seed(17)
    q, pred = torch.rand(2, 3, 3, 9, 7, dtype=torch.float64, generator=gen)
    assert torch.equal(local.align(q, pred, pred), q)
    bias = torch.tensor([0.1, -0.04, 0.02], dtype=q.dtype)[None, :, None, None]
    torch.testing.assert_close(local.align(q, pred + bias, pred), (q + bias).clamp(0, 1))
    flat = torch.ones_like(pred) * 0.5
    torch.testing.assert_close(local.align(q, flat + bias, flat), (q + bias).clamp(0, 1))
    with pytest.raises(ValueError):
        local.align(q, flat[:1], flat)


def test_local_fields_keep_examples_independent_and_gradients_finite():
    gen = torch.Generator().manual_seed(12)
    q, pred, b = torch.rand(3, 2, 3, 32, 32, generator=gen)
    for t in (q, pred, b):
        t.requires_grad_()
    out = local.align(q, b, pred)
    assert 0 <= out.min() <= out.max() <= 1
    torch.testing.assert_close(out[:1], local.align(q[:1], b[:1], pred[:1]))
    grads = torch.autograd.grad(out.square().mean(), (q, b, pred))
    for g in grads:
        assert g.isfinite().all() and g.norm() > 0
    flat = torch.full_like(q, 0.5, requires_grad=True)
    identity = local.align(flat, flat, flat)
    torch.testing.assert_close(torch.autograd.grad(identity.sum(), flat)[0], torch.ones_like(q))


@pytest.mark.parametrize("factor", [-3.0, 3.0])
def test_shared_slope_limit(factor):
    x = torch.linspace(0, 1, 7, dtype=torch.float64)[None, None, None, :].expand(2, 3, 4, 7)
    _, contrast = local.correction(x, x * (1 + factor), x)
    torch.testing.assert_close(contrast, (x - local.avg(x, 3)) * (0.5 if factor > 0 else -0.5))
