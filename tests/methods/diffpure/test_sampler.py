import unittest
import torch
from torch import nn

from advpur.common.config import load_config
from advpur.common.models.diffusion import build_diffusion, DiffusionPurifier
from advpur.common.models.upstream import guided_package


class Epsilon(nn.Module):
    def forward(self,x,t,**kwargs):return x*.1


class SamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=load_config('configs/experiments/diffpure/smoke.yaml')
        _,factory=guided_package()
        cls.process=factory.create_gaussian_diffusion(steps=1000,noise_schedule='linear')

    def test_exact_upstream_ddpm_value_and_gradient(self):
        x=torch.full((1,1,32,32),.55,requires_grad=True)
        p=DiffusionPurifier(Epsilon(),self.process,self.cfg['diffusion']['model'],self.cfg['purification'])
        torch.manual_seed(101)
        actual=p(x)
        torch.manual_seed(101)
        raw=self.process.q_sample(x*2-1,torch.tensor([1]))
        for i in [1,0]:raw=self.process.p_sample(Epsilon(),raw,torch.tensor([i]))['sample']
        expected=((raw+1)/2).clamp(0,1)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        actual_grad=torch.autograd.grad(actual.sum(),x)[0]
        expected_grad=torch.autograd.grad(expected.sum(),x)[0]
        torch.testing.assert_close(actual_grad,expected_grad)

    def test_ddim_matches_full_upstream_deterministic_path(self):
        settings={**self.cfg['purification'],'sampler':'ddim','ddim_eta':0}
        p=DiffusionPurifier(Epsilon(),self.process,self.cfg['diffusion']['model'],settings)
        x=torch.full((1,1,32,32),.55)
        torch.manual_seed(19);actual=p(x)
        torch.manual_seed(19);raw=self.process.q_sample(x*2-1,torch.tensor([1]))
        for i in [1,0]:raw=self.process.ddim_sample(Epsilon(),raw,torch.tensor([i]),eta=0)['sample']
        torch.testing.assert_close(actual,((raw+1)/2).clamp(0,1),atol=1e-6,rtol=1e-6)

    def test_frozen_unet_keeps_input_gradient(self):
        model,process=build_diffusion(self.cfg['diffusion']['model'])
        model.eval().requires_grad_(False)
        p=DiffusionPurifier(model,process,self.cfg['diffusion']['model'],self.cfg['purification'])
        x=torch.full((1,1,32,32),.55,requires_grad=True)
        grad=torch.autograd.grad(p(x).sum(),x)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()),0)

    def test_zero_noise_identity_and_nfe(self):
        settings={**self.cfg['purification'],'noise_steps':0,'sampling_steps':0}
        p=DiffusionPurifier(Epsilon(),self.process,self.cfg['diffusion']['model'],settings)
        x=torch.rand(1,1,16,16)
        self.assertIs(p(x),x)
        self.assertEqual(p.nfe,0)

    def test_ddpm_cannot_silently_skip_steps(self):
        with self.assertRaises(ValueError):DiffusionPurifier(Epsilon(),self.process,self.cfg['diffusion']['model'],{**self.cfg['purification'],'sampling_steps':1})
