import unittest

import torch

from advpur.methods.dilca.model import DiLCA


class DiLCATest(unittest.TestCase):
    def test_contrast_ablation_keeps_same_views(self):
        clean = torch.rand(2, 1, 16, 16)
        observed = (clean + torch.empty_like(clean).uniform_(-8/255, 8/255)).clamp(0, 1)
        settings = dict(width=4, diffusion_steps=8, beta_start=.0001,
                        beta_end=.02, contrast_weight=.1, temperature=.1)
        sampling = dict(sampling_steps=3, sampler="ddim", gradient_checkpointing=True)
        full = DiLCA(settings, sampling)
        ablated = DiLCA({**settings, "contrast_weight": 0}, sampling)
        ablated.load_state_dict(full.state_dict())
        torch.manual_seed(42)
        full_loss, full_terms = full.training_loss(clean, observed, auxiliary=True)
        torch.manual_seed(42)
        ablated_loss, ablated_terms = ablated.training_loss(clean, observed, auxiliary=True)
        torch.testing.assert_close(full_terms["diffusion_loss"], ablated_terms["diffusion_loss"])
        torch.testing.assert_close(full_loss - ablated_loss, .1 * full_terms["contrast_loss"])
        self.assertGreater(float(full_terms["contrast_loss"].detach()), 0)
        full_loss.backward()
        ddpm = DiLCA(settings, {**sampling, "sampling_steps": 8, "sampler": "ddpm"})
        for model in (full, ddpm):
            model.eval().requires_grad_(False)
            sample = observed[:1].clone().requires_grad_(True)
            restored = model(sample)
            self.assertEqual(restored.shape, sample.shape)
            self.assertTrue(torch.isfinite(restored).all())
            self.assertTrue(((0 <= restored) & (restored <= 1)).all())
            (gradient,) = torch.autograd.grad(restored.mean(), sample)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
