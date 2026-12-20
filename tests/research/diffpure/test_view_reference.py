import unittest

import torch

from advpur.research.diffpure.view_reference import (
    ProfileReference,
    reference_features,
    view_precision,
    trajectory_features,
)


class TestViewReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_init_reference_and_range(self):
        x = torch.rand(2, 1, 32, 32)
        p, f = reference_features(x, x)
        net = ProfileReference()
        torch.testing.assert_close(net(p, f), p)
        with torch.no_grad():
            net.net[-1].bias.fill_(-100)
        actual = net(p, f)
        self.assertTrue(torch.all(actual >= 0))
        self.assertLessEqual(float((actual - p).abs().max().detach()), 4 / 255 + 1e-7)

    def test_views_are_symmetric_and_penalize_mismatch(self):
        p = torch.full((1, 2, 4, 4), 0.03)
        near = p + 0.01
        torch.testing.assert_close(view_precision(p, near), view_precision(near, p))
        self.assertTrue(torch.all(view_precision(p, p) > view_precision(p, near)))

    def test_trajectory_channels_and_identity(self):
        observed = torch.rand(2, 1, 32, 32)
        denoised = observed * 0.75
        native, context = trajectory_features(observed, observed, denoised)
        self.assertEqual(context.shape, (2, 7, 4, 4))
        torch.testing.assert_close(
            ProfileReference(channels=7)(native, context), native
        )
