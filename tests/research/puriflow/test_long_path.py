import unittest

import torch

from advpur.research.puriflow.long_path import interventions, lowpass, rms
from advpur.research.puriflow.validation import path
from .test_puriflow import Denoiser


class TestValidationDiagnostics(unittest.TestCase):
    def test_components_and_donor_energy(self):
        torch.manual_seed(29)
        x, y = torch.rand(20, 1, 24, 24), torch.rand(20, 1, 24, 24)
        variants = interventions(x, y)
        torch.testing.assert_close(variants["final"], y)
        base = lowpass(y)
        torch.testing.assert_close(variants["original_detail"]+variants["original_mean"], x+y)
        for key in ("original_detail", "rescaled_detail", "same_class_detail", "other_class_detail"):
            torch.testing.assert_close(rms(variants[key]-base), rms(x-lowpass(x)))
        torch.testing.assert_close(lowpass(torch.ones_like(x)), torch.ones_like(x))

    def test_traced_sampler(self):
        torch.manual_seed(71)
        x = torch.rand(8, 1, 24, 24)
        cfg = dict(steps=20, lr=.01, t_min=.15, t_max=.35)
        images = path(Denoiser(), x, 19, cfg)
        self.assertEqual(images.shape, (8, 20, 1, 24, 24))
        self.assertTrue(torch.isfinite(images).all())
        torch.testing.assert_close(images[:, :5], path(Denoiser(), x, 19, dict(cfg, steps=5)))
