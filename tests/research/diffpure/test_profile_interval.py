import unittest
import torch

from advpur.research.diffpure.profile_interval import (
    BIN_EDGES,
    bounded_profile,
    contrast,
    empirical_profile,
    profile,
    profile_feedback,
)


class TestProfileInterval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(9)
        torch.set_num_threads(2)

    def test_zero_budget(self):
        x = torch.rand(4, 1, 16, 24, dtype=torch.float64)
        lo, hi = bounded_profile(x, 0)
        torch.testing.assert_close(lo, profile(x))
        torch.testing.assert_close(hi, profile(x))

    def test_random_bounded_changes_and_edges(self):
        x = torch.rand(5, 1, 24, 32, dtype=torch.float64)
        epsilon = 8 / 255
        lo, hi = bounded_profile(x, epsilon)
        d = (2 * torch.rand(40, *x.size(), dtype=x.dtype) - 1) * epsilon
        attacked = profile((x.unsqueeze(0) + d).flatten(0, 1).clamp(0, 1)).view(
            40, *lo.shape
        )
        self.assertTrue(torch.all(attacked >= lo - 1e-12))
        self.assertTrue(torch.all(attacked <= hi + 1e-12))

    def test_exact_linear_extrema_when_signs_cannot_change(self):
        x = torch.rand(1, 1, 16, 24, dtype=torch.float64, requires_grad=True)
        radius = float(contrast(x).abs().min().detach()) / 4
        p = profile(x)
        lo, hi = bounded_profile(x.detach(), radius)
        for band, i, j in [(0, 0, 0), (1, 1, 2), (0, 0, 2)]:
            value = p[0, band, i, j]
            (vector,) = torch.autograd.grad(value, x, retain_graph=True)
            sphere = x.detach() + radius * vector.sign()
            actual = profile(sphere)[0, band, i, j]
            torch.testing.assert_close(hi[0, band, i, j], actual)
            sphere = x.detach() - radius * vector.sign()
            actual = profile(sphere)[0, band, i, j]
            torch.testing.assert_close(lo[0, band, i, j], actual)

    def test_empirical_closed_interval_and_differentiability(self):
        x = torch.rand(2, 1, 24, 32, dtype=torch.float64, requires_grad=True)
        zero_table = {
            "table": [[[-1, 1] for _ in range(len(BIN_EDGES) + 1)] for _ in range(2)]
        }
        lo, hi = empirical_profile(x, zero_table)
        self.assertTrue(torch.all(lo <= profile(x)))
        self.assertTrue(torch.all(hi >= profile(x)))
        torch.testing.assert_close(profile_feedback(x, profile(x)), torch.zeros_like(x))
        edit = profile_feedback(x, hi)
        edit.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
