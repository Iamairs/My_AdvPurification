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
