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
