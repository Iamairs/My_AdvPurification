import math
import unittest

import torch
from torch import nn

from advpur.common.config import load_config
from advpur.common.models.diffusion import DiffusionPurifier
from advpur.common.models.upstream import guided_package
from advpur.methods.diffpure.asc_supervision import ASCObjective, paired_noise
from advpur.research.sar_structure.bridge import bridge_noise
from advpur.research.sar_structure.frequency import FrequencyProjection, FrequencyPurifier


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, factory = guided_package()
        cls.process = factory.create_gaussian_diffusion(steps=1000, learn_sigma=True)

    def test_end_point_and_earlier_states_of_the_offline_bridge(self):
        clean = torch.full((3, 1, 8, 8), 0.25)
        observed = clean + 0.05
        gaussian = torch.randn(clean.shape, generator=torch.Generator().manual_seed(7))
        times = torch.tensor([0, 59, 119])
        bridge = bridge_noise(self.process, clean, observed, gaussian, times, 119)
        direct = paired_noise(self.process, clean, observed, gaussian, times)
        torch.testing.assert_close(bridge[-1], direct[-1])
        self.assertTrue(torch.all((bridge[:2] - gaussian[:2]).abs() < (direct[:2] - gaussian[:2]).abs()))
        noised = self.process.q_sample(clean, times, noise=bridge)
        torch.testing.assert_close(noised[-1], self.process.q_sample(observed, times, noise=gaussian)[-1])
        torch.testing.assert_close(self.process._predict_xstart_from_eps(noised, times, bridge), clean)

    def test_bridge_asc_uses_same_base_loss_and_backpropagates(self):
        overrides = ["diffusion.checkpoint=prior.pt", "asc_training.adversarial_pairs=pairs"]
        plain = ASCObjective(load_config(
            "configs/experiments/research/sar_structure/mstar_bridge_train.yaml", overrides
        ))
        supervised = ASCObjective(load_config(
            "configs/experiments/research/sar_structure/mstar_bridge_asc_train.yaml", overrides
        ))
        layer = nn.Conv2d(1, 2, 1)
        clean = torch.full((2, 1, 8, 8), 0.55)
        observed = clean.clone()
        observed[..., 3, 4] += 0.02
        labels = torch.zeros_like(clean)
        labels[..., 3, 4] = 1
        batch = clean, observed, labels

        def model(images, times):
            return layer(images)

        torch.manual_seed(11)
        base, _ = plain(model, self.process, batch, torch.device("cpu"))
        torch.manual_seed(11)
        total, parts = supervised(model, self.process, batch, torch.device("cpu"))
        torch.testing.assert_close(base, parts["diffusion_loss"])
        torch.testing.assert_close(total, base + parts["asc_loss"])
        parts["asc_loss"].sum().backward()
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertGreater(float(layer.weight.grad.norm()), 0)

    def test_missing_pairs_are_rejected(self):
        config = load_config("configs/experiments/research/sar_structure/mstar_bridge_train.yaml")
        with self.assertRaisesRegex(ValueError, "train/val paired manifest"):
            ASCObjective(config)


class SmoothNoise(nn.Module):
    def forward(self, x, t, **kwargs):
        return x * 0.2


class FrequencyTests(unittest.TestCase):
    def test_amplitude_replacement_preserves_unconstrained_high_frequency(self):
        x = torch.arange(32, dtype=torch.float64) * (2 * math.pi / 32)
        observed = (0.5 + 0.25 * x.sin()).repeat(32, 1)[None, None]
        pred = (0.6 + 0.12 * (x + 0.4).sin() + 0.15 * (8 * x).cos()).repeat(32, 1)[None, None]
        projected = FrequencyProjection(observed, 0.1, 0.0, 0.6)(pred)
        spectrum = torch.fft.fft2(projected)
        torch.testing.assert_close(spectrum[..., 0, :2].abs(), torch.fft.fft2(observed)[..., 0, :2].abs())
        torch.testing.assert_close(spectrum[..., 0, 8], torch.fft.fft2(pred)[..., 0, 8])

    def test_phase_uses_wrapped_difference_and_keeps_estimated_amplitude(self):
        x = torch.arange(32, dtype=torch.float64) * (2 * math.pi / 32)
        observed = (0.5 + 0.2 * (x + math.pi - 0.1).cos()).repeat(32, 1)[None, None]
        pred = (0.5 + 0.3 * (x - math.pi + 0.3).cos()).repeat(32, 1)[None, None]
        projected = FrequencyProjection(observed, 0.0, 0.1, 0.15)(pred)
        coefficient = torch.fft.fft2(projected)[..., 0, 1]
        reference = torch.fft.fft2(observed)[..., 0, 1]
        torch.testing.assert_close(torch.angle(coefficient / reference), torch.full_like(coefficient.real, 0.15))
        torch.testing.assert_close(coefficient.abs(), torch.fft.fft2(pred)[..., 0, 1].abs())

    def test_each_sampler_uses_projection_and_preserves_input_gradients(self):
        _, factory = guided_package()
        process = factory.create_gaussian_diffusion(steps=1000)
        settings = load_config("configs/experiments/research/sar_structure/mstar_frequency_eval.yaml")
        image = torch.rand((2, 1, 16, 16), generator=torch.Generator().manual_seed(19), requires_grad=True)
        shape = {**settings["diffusion"]["model"], "image_size": 16}
        for sampler in ("ddim", "ddpm"):
            with self.subTest(sampler=sampler):
                sampling = {**settings["purification"], "sampler": sampler, "noise_steps": 3, "sampling_steps": 3}
                projected = FrequencyPurifier(SmoothNoise(), process, shape, sampling)
                original = DiffusionPurifier(SmoothNoise(), process, shape, sampling)
                torch.manual_seed(23)
                output = projected(image)
                torch.manual_seed(23)
                control = original(image)
                self.assertEqual(projected.nfe, original.nfe)
                self.assertGreater(float((output - control).abs().max()), 1e-4)
                grad, = torch.autograd.grad(output.sum(), image)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.norm()), 0)
