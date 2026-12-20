import unittest

import torch

from advpur.research.diffpure.profile_projection import ProfileTangent, protect_shape


class TestProfileProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(18)
        torch.set_num_threads(2)

    def test_adjoint(self):
        image = torch.rand(3, 1, 24, 32, dtype=torch.double)
        a = ProfileTangent(image)
        x = torch.randn_like(image)
        b = torch.randn_like(a.call(x))
        torch.testing.assert_close(
            (a.call(x) * b).sum(), (x * a.transpose(b)).sum(), atol=1e-12, rtol=1e-10
        )

    def test_finite_difference(self):
        image = torch.rand(2, 1, 24, 32, dtype=torch.double)
        op = ProfileTangent(image)
        incoming = torch.rand_like(image) * 1e-5
        after = ProfileTangent(image + incoming).unit
        before = op.unit
        c = op.contrast(image)
        signed = torch.cat([c, -c], 1)
        length = (
            torch.nn.functional.avg_pool2d(signed.relu(), 8)
            .flatten(2)
            .norm(dim=2)
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
        torch.testing.assert_close(
            (after - before) * length, op.call(incoming), atol=3e-10, rtol=0.02
        )

    def test_reduces_shape_motion_and_preserves_constant_edits(self):
        image = torch.rand(2, 1, 24, 32, dtype=torch.double)
        op = ProfileTangent(image)
        edit = torch.randn_like(image) * 0.02
        corrected = protect_shape(image, edit)
        self.assertTrue(
            torch.all(
                op.call(corrected).flatten(1).norm(2, dim=1)
                < op.call(edit).flatten(1).norm(2, dim=1)
            )
        )
        uniform = torch.ones_like(image) * 0.03
        torch.testing.assert_close(protect_shape(image, uniform), uniform)
