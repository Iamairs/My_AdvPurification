import unittest
from types import SimpleNamespace

import torch

from advpur.research.diffpure.step_geometry import (
    StepCorrection,
    ddim_transition,
    refine_reverse,
    action_matched_weights,
    direct_gain,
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

    def test_gain_matches_finite_transition(self):
        x = torch.rand(2, 1, 8, 8, dtype=torch.double)
        d = torch.randn_like(x) / 10
        t, past = 0.54, 0.73
        changed = ddim_transition(x, x + d, t, past) - ddim_transition(x, x, t, past)
        torch.testing.assert_close(changed, direct_gain(t, past) * d)
        self.assertEqual(direct_gain(t, 1.0), 1.0)
        controls = action_matched_weights([0, 1, 1], [0.8, 0.5, 0.1], 0.3)
        self.assertEqual(controls, [0.0, 0.5, 0.5])

    def test_actual_budget(self):
        def correction(image, estimate, timestep):
            return torch.full_like(estimate, 0.03)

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
        x = torch.zeros(2, 1, 8, 8)
        weights = [1, 0.5, 0, 1]
        out, charge = refine_reverse(
            model,
            x,
            x,
            correction,
            4,
            weights=weights,
            budget=torch.tensor([0.0, 0.01]),
            return_action=True,
        )
        torch.testing.assert_close(charge, torch.tensor([0.0, 0.01]))
        self.assertTrue(torch.isfinite(out).all())

    def test_detail_only_starts_bounded_and_zero(self):
        x = torch.rand(2, 1, 24, 32)
        model = StepCorrection(cap=2 / 255, detail_only=True)
        t = torch.zeros(len(x), dtype=torch.long)
        torch.testing.assert_close(model(x, x, t), torch.zeros_like(x))
        with torch.no_grad():
            model.predict[-1].weight.fill_(100)
        self.assertLessEqual(model(x, x, t).abs().max().item(), 2 / 255 + 1e-7)
