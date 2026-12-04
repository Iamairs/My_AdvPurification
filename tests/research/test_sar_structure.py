import unittest

import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.sar_structure.response import (
    ResponseCorrection,
    contrast_kernel,
    measure_predictions,
    scatter_contrast_loss,
)


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.observed = torch.full((1, 1, 13, 13), 0.2)
        self.observed[..., 6, 6] = 0.5
        self.kernel = contrast_kernel(self.observed)
        self.config = dict(mode="interval", epsilon=8 / 255, tau=16 / 255, iterations=8, step_size=0.2)

    def test_fixed_kernel_obeys_budget_bound(self):
        epsilon = self.config["epsilon"]
        perturbation = self.kernel.sign() * epsilon
        torch.testing.assert_close(F.conv2d(perturbation, self.kernel), torch.full((1, 1, 1, 1), 2 * epsilon))
        self.assertLess(F.conv2d(torch.ones_like(self.observed), self.kernel).abs().max().item(), 1e-6)

    def test_interval_allows_small_changes_and_corrects_large_changes(self):
        near = self.observed.clone()
        near[..., 6, 6] -= 0.03
        correction = ResponseCorrection(self.config)
        torch.testing.assert_close(correction(near, self.observed), near, rtol=0, atol=0)
        point = ResponseCorrection({**self.config, "mode": "gated_point"})
        self.assertGreater(point(near, self.observed)[..., 6, 6].item(), near[..., 6, 6].item())

        far = torch.full_like(self.observed, 0.2).requires_grad_()
        corrected = correction(far, self.observed)
        self.assertGreater(corrected[..., 6, 6].item(), 0.30)
        self.assertLess(corrected[..., 6, 6].item(), self.observed[..., 6, 6].item())
        self.assertTrue(torch.isfinite(torch.autograd.grad(corrected.square().sum(), far)[0]).all())

    def test_training_contrast_penalty_uses_spatial_labels(self):
        restored = torch.full_like(self.observed, 0.2).requires_grad_()
        weights = torch.zeros_like(restored)
        weights[..., 6, 6] = 1
        loss = scatter_contrast_loss(restored, self.observed, weights)
        torch.testing.assert_close(loss, torch.tensor([0.09]))
        loss.sum().backward()
        self.assertLess(restored.grad[..., 6, 6].item(), 0)
        torch.testing.assert_close(scatter_contrast_loss(self.observed, self.observed, weights), torch.zeros(1))

    def test_metric_describes_the_samples_used_for_prediction(self):
        class System(nn.Module):
            def purify(self, x):
                return x * 0.5

            def classify(self, x):
                return x.flatten(1).sum(1, keepdim=True)

        system = System()
        scores, before, after = measure_predictions(system, self.observed, self.observed, 2)
        torch.testing.assert_close(scores, system.classify(system.purify(self.observed)))
        torch.testing.assert_close(before, torch.zeros_like(before))
        self.assertGreater(after.item(), 0)
