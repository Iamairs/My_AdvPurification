import unittest

import torch
from torch import nn

from advpur.common.models.diffusion import DiffusionPurifier
from advpur.research.diffpure.reference_mechanism.fixed_correction import correct_image
from advpur.research.diffpure.shared_restore.shared import SharedRestore
from .test_trajectory_reference import Process
from .test_trajectory_schedule import Tiny


class Noise(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.parameter = nn.Parameter(torch.tensor(.6, dtype=torch.double), requires_grad=False)

    def forward(self, x, t):
        self.calls.append(int(t[0]))
        return x*self.parameter + .01


class CountingProcess(Process):
    def p_mean_variance(self, model, state, t, clip_denoised, denoised_fn=None):
        value = .97*state+.03*model(state, t)
        if denoised_fn is not None:
            value = denoised_fn(value)
        return {"pred_xstart": value.clamp(-1, 1) if clip_denoised else value}


class TestSharedRestore(unittest.TestCase):
    def setUp(self):
        class Readout(nn.Module):
            def forward(self, z):
                return z[:, :2].flip(1)
        self.noise = Noise()
        prior = DiffusionPurifier(self.noise, CountingProcess(), {},
                                  dict(noise_steps=180, sampling_steps=20, sampler="ddim", gradient_checkpointing=False))
        self.model = SharedRestore(prior, Tiny(), Readout())
        self.x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        self.field = torch.full_like(self.x, .15)

    def test_one_network_all_time_steps_and_matching_previous_equations(self):
        self.assertEqual(len([m for m in self.model.modules() if isinstance(m, Noise)]), 1)
        for paired in (True, False):
            self.noise.calls.clear()
            out = self.model(self.x, self.field, paired=paired)
            expected = [179]*(1+int(paired))+torch.linspace(0, 179, 20).round().long().flip(0).tolist()
            self.assertEqual(self.noise.calls, expected)
            target = correct_image(self.model, self.x, self.field,
                                   second_noise=-self.field if paired else None, source="endpoint")
            torch.testing.assert_close(out, target, atol=0, rtol=0)
            with torch.no_grad():
                torch.testing.assert_close(out, self.model(self.x, self.field, paired=paired))
        self.assertTrue(torch.autograd.gradcheck(lambda z: self.model(z, self.field), (self.x,), atol=1e-5))

    def test_descriptors_match_and_order_is_preserved(self):
        _, ref = self.model.observe(self.x, self.field)
        torch.testing.assert_close(self.model.reference(self.x, self.field), ref)
        with self.assertRaises(ValueError):
            self.model(self.x, self.field[:, :1])
