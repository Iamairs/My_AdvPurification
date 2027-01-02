import unittest

import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.puriflow.sampler import PuriFlow, ScoreOptO
from advpur.research.puriflow.super_resolution import MDSR2, resize, settings


class Repeat(nn.Module):
    def forward(self, x):
        assert x.shape[1] == 3
        return F.interpolate(x, scale_factor=2, mode="nearest")


class Denoiser(nn.Module):
    def forward(self, z, sigma):
        return z/(1+sigma) + .04*z.square()


class TestPuriFlow(unittest.TestCase):
    def test_channel_handling_and_order(self):
        torch.manual_seed(9)
        for channels in (1, 3):
            x = torch.rand(3, channels, 8, 8).requires_grad_()
            for down in ("area", "bicubic_aa"):
                z = resize(x, Repeat(), down)
                self.assertEqual(x.shape, z.shape)
                if down == "area":
                    torch.testing.assert_close(x, z)
                grad, = torch.autograd.grad(z.square().sum(), x)
                self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float((resize(x.detach(), None)-x.detach()).detach().abs().max()), .001)
        with self.assertRaises(ValueError):
            resize(x, nn.Identity())

    def test_iosd_differentiates_denoiser(self):
        spec = dict(steps=3, lr=.015, t_min=.4, t_max=.6)
        model = ScoreOptO(Denoiser(), spec)
        fn = PuriFlow(Repeat(), model)
        x = torch.linspace(.3, .7, 24).view(2, 3, 2, 2).requires_grad_()
        y = fn(x, seed=31)
        g, = torch.autograd.grad(y.square().sum(), x)
        d = torch.cos(x.detach()*4)
        with torch.no_grad():
            z = model(x.detach(), seed=31)
            vals = [fn(x+a*d, seed=31).square().sum() for a in [.0005, -.0005]]
        torch.testing.assert_close(y.detach(), z)
        self.assertTrue(torch.isfinite(g).all())
        torch.testing.assert_close((g*d).sum(), (vals[0]-vals[1])/.001, atol=.003, rtol=.01)
        self.assertFalse(torch.allclose(y, x))

    def test_architecture(self):
        self.assertEqual(sum(p.numel() for p in MDSR2().parameters()), 7954011)
        self.assertEqual(settings()["mdsr"]["scale"], 2)
        self.assertEqual(settings()["iosd"]["steps"], 5)
