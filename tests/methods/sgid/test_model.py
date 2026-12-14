import unittest

import torch

from advpur.methods.sgid.model import SGID


class SGIDTest(unittest.TestCase):
    def test_three_arms_and_differentiable_threshold(self):
        torch.manual_seed(7)
        clean = torch.rand(2, 1, 16, 16)
        observed = (clean + torch.empty_like(clean).uniform_(-8/255, 8/255)).clamp(0, 1)
        settings = dict(width=4, beta_min=.1, beta_max=8., min_time=.01,
                        structure_weight=.1, detail_weight=1., keypoint_temperature=.12)
        sampling = dict(sampling_steps=4, sampler="vpsde", gradient_checkpointing=True)
        for variant in ("low_frequency", "high_frequency", "full"):
            model = SGID({**settings, "variant": variant}, sampling)
            loss, terms = model.training_loss(clean, observed, auxiliary=True)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertEqual("detail_loss" in terms, variant != "low_frequency")
            self.assertEqual("structure_loss" in terms, variant == "full")
            if variant == "full":
                self.assertGreater(float(model.structure.threshold[-1].weight.grad.abs().sum()), 0)
            model.eval().requires_grad_(False)
            sample = observed[:1].clone().requires_grad_(True)
            output = model(sample)
            self.assertEqual(output.shape, sample.shape)
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(((0 <= output) & (output <= 1)).all())
            (gradient,) = torch.autograd.grad(output.mean(), sample)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
