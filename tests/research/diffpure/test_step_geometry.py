import unittest
from types import SimpleNamespace

import torch

from advpur.research.diffpure.step_geometry import (
    StepCorrection,
    ddim_transition,
    refine_reverse,
)


class TestStepGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_starts_at_identity_and_can_learn(self):
        x = torch.rand(2, 1, 24, 32)
        z = torch.rand_like(x)
        time = torch.tensor([25, 110])
        module = StepCorrection()
        d = module(x, z, time)
        torch.testing.assert_close(d, torch.zeros_like(x))
        (d - 0.015).square().mean().backward()
        self.assertGreater(float(module.predict[-1].weight.grad.abs().sum()), 0)

    def test_bounded_edit(self):
        x = torch.rand(2, 1, 24, 32)
        time = torch.tensor([0, 179])
        module = StepCorrection()
        with torch.no_grad():
            module.predict[-1].weight.fill_(500)
        value = module(x, (1 - x), time)
        self.assertEqual(value.shape, x.shape)
        self.assertLessEqual(float(value.detach().abs().max()), 4 / 255 + 1e-7)

    def test_deterministic_ddim_consistency(self):
        x = torch.randn(2, 1, 8, 8, dtype=torch.double)
        noise = torch.randn_like(x)
        a, ap = 0.52, 0.74
        state = a**0.5 * x + (1 - a) ** 0.5 * noise
        torch.testing.assert_close(
            ddim_transition(state, x, a, ap), ap**0.5 * x + (1 - ap) ** 0.5 * noise
        )
        torch.testing.assert_close(ddim_transition(state, x, a, 1.0), x)

    def test_weights_follow_reversed_time(self):
        seen = []

        def correction(image, estimate, timestep):
            seen.append(timestep[0].item())
            return torch.zeros_like(estimate)

        model = SimpleNamespace(
            noise_steps=4,
            noise_model=None,
            process=SimpleNamespace(
                alphas_cumprod=[0.9, 0.8, 0.7, 0.6],
                p_mean_variance=lambda model, state, timestep, clip_denoised: {
                    "pred_xstart": torch.zeros_like(state)
                },
            ),
        )
        x = torch.zeros(1, 1, 8, 8)
        refine_reverse(model, x, x, correction, 4, weights=[1, 1, 0, 0])
        self.assertEqual(seen, [1, 0])
