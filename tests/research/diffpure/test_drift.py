import pytest
import torch

from advpur.research.diffpure.paired_displacement import drift, drift_controls as c


def test_gate_requires_both_and_has_no_position_prior():
    h = torch.tensor([[[[0.0, 1.0, 40 / 255, 1.0]]]])
    y = torch.tensor([[[[1.0, 0.0, 0.6, 1.0]]]])
    v = drift.fuse(h, y)
    torch.testing.assert_close(v, torch.tensor([[[[1.0, 0.0, (0.6 + 40 / 255) / 2, 1.0]]]]))
    torch.testing.assert_close(drift.fuse(h.roll(1), y.roll(1)), v.roll(1))
    with pytest.raises(ValueError):
        drift.fuse(h, y, 0)


@pytest.mark.parametrize("kind", ["random", "constant", "sparse"])
def test_match_is_per_image_convex_and_works_for_zero_dose(kind):
    rng = torch.Generator().manual_seed(7401)
    h, y = torch.rand((2, 4, 1, 16, 16), generator=rng)
    if kind == "constant":
        h = y
    if kind == "sparse":
        h[:, :, 1:, :] = 0
        y[1] = 0
    p = drift.retention(torch.minimum(h, y))
    for out in c.matched(h, y, p):
        torch.testing.assert_close(c.norm(out - y), c.norm(drift.fuse(h, y) - y), atol=2e-6, rtol=0.0)
        assert out.min() >= 0 and out.max() <= 1


def test_fusion_preserves_gradients_and_is_samplewise():
    g = torch.Generator().manual_seed(27)
    a, b, w = [torch.rand((2, 1, 16, 16), generator=g, requires_grad=True) for _ in range(3)]
    result = c.variants(dict(raw=a, b=b, wide=w))["min40"]
    torch.testing.assert_close(result[:1], drift.fuse((2 * b[:1] - a[:1]).clamp(0, 1), w[:1]))
    for grad in torch.autograd.grad(result.mean(), (a, b, w)):
        assert torch.isfinite(grad).all() and grad.norm() > 0
