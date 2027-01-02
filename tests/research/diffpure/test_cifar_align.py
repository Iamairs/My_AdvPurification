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


def tools_path(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )


def test_conditional_ratio_uses_originals_as_clusters(monkeypatch):
    tools_path(monkeypatch)
    import numpy as np
    import cifar_align_report as report

    values = np.array([[1.0, 0.0], [1.0, 1.0]])
    eligible = np.array([[True, True], [True, False]])
    w = np.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    n, mu, lo, hi = report.estimate(values, w, eligible)
    assert n == 3 and mu == pytest.approx(2 / 3)
    np.testing.assert_allclose([lo, hi], np.quantile([2 / 3, 1.0, 0.0], [0.025, 0.975]))
    assert report.estimate(values, w, ~np.ones_like(eligible)) is None


def test_direction_after_clipping_and_offline_swaps(monkeypatch):
    tools_path(monkeypatch)
    import cifar_align_score as score
    from cifar_align_swap import swaps

    x = torch.full((2, 3, 7, 9), 0.7)
    before = x - 0.2
    after = x - 0.1
    row = score.direction(before, after, x)
    assert all(row["better"])
    assert row["gain"][0] == pytest.approx(0.03 * 255**2)
    assert row["cos"][0] == pytest.approx(1.0, abs=2.0e-6)
    assert score.direction(before, before, x)["cos"] == [None, None]
    views = {"variance_new": before, "variance_fix": after}
    clean = {"variance_new": x, "variance_fix": x + 0.025}
    out = dict(swaps(views, clean, "variance", x * 0.1))
    torch.testing.assert_close(out["bias"], before + 0.025)
    torch.testing.assert_close(out["response"], after - 0.025)
    torch.testing.assert_close(out["remove"], before + 0.025)
    torch.testing.assert_close(out["insert"], after - 0.025)
    with pytest.raises(ValueError):
        list(swaps(views, clean, "variance", x * 0))
