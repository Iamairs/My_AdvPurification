import pytest
import torch

from advpur.research.regional.attribution import (
    blend_masks,
    decompose,
    hybrids,
    indicators,
)


def test_shapley_additive_and_interaction():
    bits = indicators(5, dtype=torch.float64)
    additive = torch.tensor([0.0, 1.0, -2.0, 3.0, -4.0], dtype=torch.float64)
    values = bits @ additive + 4 * bits[:, 1] * bits[:, 3]
    expected = additive.clone()
    expected[[1, 3]] += 2
    torch.testing.assert_close(decompose(values, 5), expected)
    v = torch.randn(6, 4, 32, dtype=torch.float64)
    torch.testing.assert_close(decompose(v, 5).sum(-1), v[..., -1] - v[..., 0])
    with pytest.raises(ValueError):
        decompose(v, 4)


def test_hybrid_endpoints_and_complement():
    mask = (
        torch.nn.functional.one_hot(torch.randint(5, (3, 19, 17)), 5)
        .permute(0, 3, 1, 2)
        .float()
    )
    x, y = torch.rand(2, 3, 1, 19, 17)
    for w in (1, 5):
        combined = blend_masks(mask, w)
        bits = indicators(5)
        z = hybrids(x, y, combined, bits)
        torch.testing.assert_close(z[:, :1], x, rtol=0, atol=0)
        torch.testing.assert_close(z[:, -1:], y, rtol=0, atol=0)
        torch.testing.assert_close(z + z.flip(1), (x + y).expand_as(z))
        assert z.min() >= 0 and z.max() <= 1


def test_owen_split_keeps_parent_contribution():
    from advpur.research.regional.attribution import split_contributions

    torch.manual_seed(128)
    x = torch.randn(2, 4, 32, dtype=torch.float64)
    partial = torch.randn(2, 4, 16, 2, dtype=x.dtype)
    for j in range(5):
        split = split_contributions(x, partial, j)
        torch.testing.assert_close(split.sum(-1), decompose(x, 5)[..., j])
        torch.testing.assert_close(
            split.flip(-1), split_contributions(x, partial.flip(-1), j)
        )
    bits = indicators(5, dtype=torch.float64)
    f = bits[:, 0] * 0.5 + bits[:, 2] * 5
    others = f[bits[:, 2] == 0]
    g = torch.stack([others + 1, others + 4], -1)
    torch.testing.assert_close(
        split_contributions(f, g, 2), torch.tensor([1.0, 4.0], dtype=f.dtype)
    )
