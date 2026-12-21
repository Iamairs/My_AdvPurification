import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[3] / "scripts/research/diffpure"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from collect_noise_gap import gap
    from fit_noise_gap import fit_clean_filter, assemble, COLUMNS
    from audit_noise_gap import direction


class TestNoiseGap(unittest.TestCase):
    def test_unclipped_identity(self):
        y = torch.full((2, 1, 8, 8), 0.9)
        n = torch.randn_like(y)
        state = 0.8 * (2 * y - 1) + 0.6 * n
        r, pred = gap(y, state, n, n - 2, 0.64)
        torch.testing.assert_close(r, torch.full_like(r, -0.75))
        self.assertTrue(torch.equal(pred, torch.ones_like(y)))
        self.assertFalse(torch.allclose(y - pred, r))

    def test_known_clean_convolution(self):
        generator = torch.Generator().manual_seed(81)
        noise = torch.randn((4, 1, 16, 16), generator=generator)
        response = 0.31 * F.avg_pool2d(noise, 3, 1, 1)
        estimate = fit_clean_filter(noise, response)
        torch.testing.assert_close(F.conv2d(noise, estimate, padding=3), response)

    def test_columns(self):
        x = torch.ones(2, 3, 1, 4, 4)
        result = assemble(dict(x=x, gap=x * 3), COLUMNS["gap"])
        self.assertEqual(result.shape, (2, 3, 8, 4, 4))
        self.assertEqual(result[:, :, 3].mean().item(), 3)
        self.assertFalse(result[:, :, [1, 2, 4, 5, 6, 7]].any())

    def test_direction(self):
        field = torch.arange(-8192, 8192).view(1, 1, 128, 128).float()
        self.assertTrue((direction(field, field) > 0).all())
        self.assertTrue((direction(-field, field) < 0).all())
