import unittest

import torch

from advpur.research.diffpure.aspect_profile import match_energy, profile_update
from advpur.research.diffpure.contrast_weight import contrast_confidence, edit_variants


class TestProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_correction_for_identity(self):
        x = torch.rand(2, 1, 32, 32)
        torch.testing.assert_close(profile_update(x, x), torch.zeros_like(x))

    def test_gently_bounded_and_differentiable(self):
        clean = torch.rand(2, 1, 32, 32)
        z = (clean * 0.5).detach().requires_grad_()
        change = profile_update(clean, z)
        self.assertLessEqual(float(change.abs().max().detach()), 4 / 255 + 1e-7)
        self.assertGreater(float(change.abs().mean().detach()), 0)
        change.square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0)

    def test_controls_match_edit_energy(self):
        f = torch.randn(2, 1, 64, 64)
        x = torch.zeros_like(f)
        x[:, :, 26:38, 23:41] = 0.9
        conf = contrast_confidence(x)
        self.assertGreater(float(conf.max()), 0)
        tuned = edit_variants(f, conf)
        target = tuned["contrast_mask"].flatten(1).norm(dim=1)
        for k in ("equal_rms", "shifted_mask"):
            torch.testing.assert_close(tuned[k].flatten(1).norm(dim=1), target)
        torch.testing.assert_close(
            match_energy(f, tuned["contrast_mask"]).flatten(1).norm(dim=1), target
        )
