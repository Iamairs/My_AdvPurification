import copy
import gc
import unittest

import torch
from torch import nn
import torchsde

from advpur.common.config import load_config
from advpur.methods.diffpure.sde import SDEPurifier, original_sde_class


class NoiseModel(nn.Module):
    def forward(self, x, t, **kwargs):
        return torch.cat([x*.1, torch.zeros_like(x)], 1)


class SDETests(unittest.TestCase):
    def settings(self):
        config = load_config('configs/experiments/diffpure/smoke.yaml')
        model = {**config['diffusion']['model'], 'learn_sigma': True}
        settings = {**config['purification'], 'sampler': 'sde', 'noise_steps': 3,
                    'sde': {'dt': .001, 'epsilon': 1e-5, 'gradient': 'adjoint'}}
        return model, settings

    def test_original_drift_matches_vp_formula(self):
        cls = original_sde_class()
        sde = cls(NoiseModel(), img_shape=(1,4,4))
        t = torch.tensor([.05]); x = torch.full((1,16), .2)
        beta = .1+t*(20-.1)
        alpha = torch.exp(-.5*(20-.1)*t*t-.1*t)
        score = -.1*x/(1-alpha).sqrt()[:,None]
        expected = -.5*beta[:,None]*x-beta[:,None]*score
        torch.testing.assert_close(sde.rvpsde_fn(t,x),expected)

    def test_wrapper_values_and_gradients_match_original_solver(self):
        model, settings = self.settings()
        purifier = SDEPurifier(NoiseModel(),model,settings)
        x = torch.full((1,1,32,32), .55, requires_grad=True)
        noise = torch.zeros_like(x)
        actual = purifier(x,noise=noise,brownian_entropy=123)
        alpha = (1-purifier.rev_vpsde.discrete_betas).cumprod(0)[2]
        state = ((x*2-1)*alpha.sqrt()).flatten(1)
        times = torch.linspace(.997,.99999,2)
        bm = torchsde.BrownianInterval(t0=.997,t1=.99999,size=state.shape,entropy=123)
        expected = (torchsde.sdeint_adjoint(purifier.rev_vpsde,state,times,method='euler',dt=.001,bm=bm)[-1].reshape_as(x)+1)/2
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        ga = torch.autograd.grad(actual.sum(),x)[0]
        ge = torch.autograd.grad(expected.sum(),x)[0]
        torch.testing.assert_close(ga,ge,atol=0,rtol=0)
        self.assertGreater(float(ga.norm()),0)

    def test_fresh_forward_brownian_noise_and_zero_identity(self):
        model, settings = self.settings()
        purifier = SDEPurifier(NoiseModel(),model,settings)
        x = torch.full((1,1,32,32),.55)
        self.assertFalse(torch.equal(purifier(x),purifier(x)))
        settings['noise_steps']=0
        self.assertIs(SDEPurifier(NoiseModel(),model,settings)(x),x)

    def test_inference_releases_brownian_cycles_without_changing_values(self):
        model, settings = self.settings()
        purifier = SDEPurifier(NoiseModel(),model,settings)
        x = torch.full((1,1,32,32), .55)
        noise = torch.zeros_like(x)
        enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        def intervals():
            return sum(type(obj) is torchsde.BrownianInterval for obj in gc.get_objects())
        baseline = intervals()
        try:
            with torch.no_grad():
                expected = purifier._forward(x, noise=noise, brownian_entropy=123)
                self.assertGreater(intervals(), baseline)
                gc.collect()
                for _ in range(4):
                    actual = purifier(x, noise=noise, brownian_entropy=123)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    self.assertEqual(intervals(), baseline)
        finally:
            gc.collect()
            if enabled:
                gc.enable()

    def test_multi_round_is_not_silently_changed(self):
        model, settings = self.settings();settings['rounds']=2
        with self.assertRaises(ValueError):SDEPurifier(NoiseModel(),model,settings)
