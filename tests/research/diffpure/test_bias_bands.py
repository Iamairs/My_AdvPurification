import unittest
import torch

from advpur.research.diffpure.bias_bands import (
    radial_dct,
    fourier_annulus,
    BandSeparatedPurifier,
)
from advpur.research.diffpure.profile_projection import ProfileTangent, protect_shape


class TestBiasBands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_dct_is_orthogonal_and_ignores_dc(self):
        field = torch.randn(2, 1, 32, 40, dtype=torch.float64)
        cut = torch.tensor([0.05, 0.10], dtype=field.dtype)
        keep = radial_dct(field, high=cut)
        torch.testing.assert_close(
            radial_dct(keep, high=cut), keep, atol=1e-10, rtol=1e-9
        )
        torch.testing.assert_close(
            keep.mean((2, 3)), torch.zeros(2, 1, dtype=keep.dtype), atol=1e-10, rtol=0
        )
        self.assertAlmostEqual(float(((field - keep) * keep).sum()), 0, places=10)

    def test_preserving_shape_cannot_edit_outside_the_mid_band(self):
        image = torch.rand(2, 1, 32, 40, dtype=torch.float64)
        field = torch.rand_like(image) * 0.05
        mid = fourier_annulus(image, 1 / 32, 1 / 8)
        raw = mid(field)
        changed = protect_shape(image, raw, subspace=mid)
        torch.testing.assert_close(mid(changed), changed, atol=1e-10, rtol=1e-9)
        tangent = ProfileTangent(image)
        self.assertLess(
            float(tangent.call(changed).norm()), float(tangent.call(raw).norm())
        )

    def test_forward_changes_input_and_preserves_backpropagation(self):
        class InputBias(torch.nn.Module):
            def forward(self, image):
                return image * 0.02

        model = BandSeparatedPurifier(torch.nn.Identity(), InputBias(), medium=True)
        x = (0.1 + 0.8 * torch.rand(2, 1, 32, 40, dtype=torch.float64)).requires_grad_()
        y = model(x)
        self.assertGreater(float((x - y).abs().max().detach()), 0)
        self.assertTrue(torch.all((y >= 0) & (y <= 1)))
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_trained_branch_invokes_the_diffusion_model_once(self):
        class Counter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return x

        diffusion = Counter()
        module = BandSeparatedPurifier(
            diffusion, torch.nn.Identity(), long_estimator=torch.nn.Identity()
        )
        x = torch.rand(1, 1, 32, 32, dtype=torch.float64) * 0.1 + 0.4
        y = module(x)
        self.assertEqual(diffusion.calls, 1)
        self.assertGreater(float((x - y).abs().max()), 0)
