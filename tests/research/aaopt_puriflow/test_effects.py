import unittest

import numpy as np
import torch

from advpur.research.aaopt_puriflow.decomposition import parts


class TestEffects(unittest.TestCase):
    def test_equal_output_is_all_clean_bias(self):
        clean = torch.rand(3, 1, 16, 16)
        processed = clean*.9
        d = parts(clean, processed, processed)
        np.testing.assert_array_equal(d["total_mse"], d["clean_mse"])
        np.testing.assert_array_equal(d["response_rmse"], np.zeros(3))

    def test_cross_term_may_be_negative(self):
        clean = torch.rand(8, 3, 8, 8)
        d = parts(clean, clean*.6, clean*.9)
        self.assertTrue((d["cross"] < 0).all())
        np.testing.assert_allclose(d["total_mse"], d["clean_mse"]+d["response_mse"]+d["cross"])

    def test_ssim_agrees_with_independent_fp64(self):
        from advpur.research.diffpure.reference_mechanism.image_measures import structural_similarity
        from advpur.research.aaopt_puriflow.structure import characterize
        g = torch.Generator().manual_seed(7)
        x = torch.rand(3, 1, 128, 128, generator=g).square()*.5
        x[:, :, 56:64, 42:70] += .5
        y = .4-.5*x
        test = characterize(x[:, 0].numpy(), y[:, 0].numpy())
        self.assertTrue((test["far_corr"] < -.99).all())
        numpy_ssim = test["ssim64"]
        np.testing.assert_allclose(numpy_ssim, structural_similarity(x, y).numpy(), atol=2e-6)
