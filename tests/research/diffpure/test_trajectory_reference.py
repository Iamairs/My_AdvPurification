import unittest

import torch
from torch import nn

from advpur.common.models.diffusion import DiffusionPurifier
from advpur.research.diffpure.trajectory_reference import moments, trajectory
from advpur.research.diffpure.trajectory_readout import (
    agreement_radius, first_estimate, FirstStepReference, SemanticReference,
)


class Process:
    num_timesteps = 180
    alphas_cumprod = [1 - (i+1)/400 for i in range(180)]

    def q_sample(self, x, t, noise):
        assert (t == 179).all()
        return x*.7 + noise*.2

    def p_mean_variance(self, model, state, t, clip_denoised, denoised_fn=None):
        value = state*.97
        if denoised_fn is not None:
            value = denoised_fn(value)
        return {"pred_xstart": value.clamp(-1, 1) if clip_denoised else value}


class TestTrajectory(unittest.TestCase):
    def test_feature_site_permutation(self):
        h = torch.randn(4, 3, 5, 6)
        shuffled = h.flatten(2)[:, :, torch.randperm(30)].reshape_as(h)
        torch.testing.assert_close(moments(h), moments(shuffled))

    def test_observer_and_one_step(self):
        pur = DiffusionPurifier(nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        x = torch.linspace(.1, .9, 16).view(1, 1, 4, 4).requires_grad_()
        noise = torch.zeros_like(x)
        initial = pur.process.q_sample(2*x-1, torch.tensor([179]), noise)
        expected = ((pur._reverse(initial)+1)/2).clamp(0, 1)
        first, mid, end = trajectory(pur, x, noise)
        torch.testing.assert_close(end, expected, rtol=0, atol=0)
        torch.testing.assert_close(first, first_estimate(pur, x, noise), rtol=0, atol=0)
        for v in (first, mid, end):
            grad, = torch.autograd.grad(v.sum(), x, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_regression_grad_and_shapes(self):
        model = SemanticReference([torch.randn(12, 1, 5).double()], torch.randn(12, 4).double())
        v = torch.randn(2, 1, 5, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: model([z]), (v,)))
        with self.assertRaises(ValueError):
            model([v.expand(-1, 2, -1)])

    def test_hull_distance_and_conflict(self):
        head = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        points = torch.tensor([[[3., 1.], [1., 0.]], [[3., 1.], [0., 1.]]])
        torch.testing.assert_close(agreement_radius(points, head),
                                   torch.tensor([1., -1.]) / 2**.5)

    def test_reference_ignores_layer_four(self):
        ref = FirstStepReference(torch.randn(12, 1920), torch.randn(12, 7))
        head = nn.Linear(7, 3)
        v = torch.randn(3, 1920, requires_grad=True)
        target, radius = ref.from_stats(v, head)
        grad, = torch.autograd.grad(target.sum()+radius.sum(), v)
        self.assertTrue(torch.isfinite(grad).all() and grad[:, :896].abs().sum() > 0)
        self.assertEqual(grad[:, 896:].abs().sum().item(), 0)
