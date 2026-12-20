import unittest
from types import SimpleNamespace
import torch
from torch import nn
from advpur.research.diffpure.bias import Bias, BiasCorrectedPurifier, box, synthetic
from scripts.research.diffpure.train_bias_teacher import paired_difference


class TestBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_estimator(self):
        x = torch.rand(3, 1, 128, 128)
        for detail in (True, False):
            model = Bias(detail)
            out = model(x)
            self.assertEqual(out.shape, x.shape)
            self.assertLessEqual(float(out.detach().abs().max()), 8 / 255 + 1e-6)
            torch.testing.assert_close(out[:1], model(x[:1]))

    def test_shared_noise(self):
        x = torch.rand(8, 1, 128, 128)
        y = synthetic(x, 0)
        torch.testing.assert_close(y[::5], x[::5])
        self.assertLessEqual(float((x - y).abs().max()), 10 / 255 + 1e-6)
        # Toy affine teacher, both routes stay away from the clipping boundary.
        teacher = SimpleNamespace(
            process=SimpleNamespace(
                q_sample=lambda inp, t, noise: inp / 2 + noise * 0.1
            ),
            _reverse=lambda s: s,
        )
        pred = paired_difference(teacher, x, y, torch.rand_like(x))
        torch.testing.assert_close(pred, box(y - x, 9) * 0.5)

    def test_identical_pairs_need_no_teacher(self):
        x = torch.rand(2, 1, 128, 128)
        torch.testing.assert_close(
            paired_difference(None, x, x, x), torch.zeros_like(x)
        )

    def test_gradient_reaches_both_paths(self):
        class Scale(nn.Module):
            def __init__(self, a):
                super().__init__()
                self.a = nn.Parameter(torch.tensor(a))

            def forward(self, x):
                return x * self.a

        model = BiasCorrectedPurifier(Scale(0.9), Scale(0.1), 2)
        x = torch.full((2, 1, 8, 8), 0.4, requires_grad=True)
        model(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.7))
        self.assertTrue(model.estimator.a.grad < 0 and model.purifier.a.grad > 0)
