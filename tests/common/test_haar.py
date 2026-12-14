import unittest

import torch

from advpur.common.models.haar import haar_merge, haar_split


class HaarTest(unittest.TestCase):
    def test_energy_round_trip_and_gradient(self):
        images = torch.rand(2, 3, 16, 16, requires_grad=True)
        bands = haar_split(images)
        torch.testing.assert_close(sum(b.square().sum() for b in bands), images.square().sum())
        reconstructed = haar_merge(*bands)
        torch.testing.assert_close(reconstructed, images)
        reconstructed.sum().backward()
        torch.testing.assert_close(images.grad, torch.ones_like(images))
