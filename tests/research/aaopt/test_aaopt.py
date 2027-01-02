import unittest

import torch
from torch import nn

from advpur.research.aaopt import network, pairs, train
from advpur.research.aaopt.sampler import AAOpt, Recipe
from advpur.research.aaopt_puriflow.optimization import AdditiveVP, adam


class Denoise(nn.Module):
    def forward(self, z, t):
        return z / (1 + t**2) + .015*z.sin()


class Epsilon(nn.Module):
    def forward(self, x, t):
        return x * .9 + t[:, None, None, None] / 1500.


class TestAAOpt(unittest.TestCase):
    def test_scale_and_likelihood(self):
        spec = Recipe(**pairs.plan()["inference"])
        self.assertEqual(spec, Recipe())
        x = torch.linspace(.2, .8, 24).view(2, 3, 2, 2)
        differences = {}
        for mode in ("public", "paper", "prior"):
            out = []
            fn = AAOpt(Denoise(), Epsilon(), mode=mode)
            a = fn(x, seed=3, callback=lambda i, x, g, h, t: out.append((g, h, x)))
            b = fn(x, seed=3)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(len(out), 20)
            differences[mode] = out[0]
        g, h, y = differences["public"]
        torch.testing.assert_close(g, differences["paper"][0])
        torch.testing.assert_close(h, -differences["paper"][1])
        self.assertGreater(float(h.abs().max()), .01)
        self.assertEqual(float(differences["prior"][1].abs().max()), 0)
        ref = (g+.25*h) / (8*3*2*2)
        torch.testing.assert_close(y, 2*x-1-.1*ref/(ref.abs()+1e-8), atol=1e-6, rtol=0)

    def test_outer_derivative(self):
        torch.manual_seed(2027)
        fn = AAOpt(Denoise(), Epsilon(), spec=Recipe(steps=3, lr=.02))
        x = torch.rand(2, 1, 3, 3).requires_grad_()
        d = torch.randn_like(x)
        val = lambda x: fn(x, seed=3, raw=True).square().sum()
        grad = torch.autograd.grad(val(x), x)[0]
        with torch.no_grad():
            fd = (val(x+1e-3*d)-val(x-1e-3*d))/.002
        self.assertTrue(torch.isfinite(grad).all())
        torch.testing.assert_close((d*grad).sum(), fd, rtol=.01, atol=.002)
        g, = torch.autograd.grad(adam(x, x*0, (0., 0., 0), .1)[0].sum(), x)
        torch.testing.assert_close(g, torch.ones_like(x))

    def test_vp_additive_conversion(self):
        fn = AdditiveVP(Epsilon())
        z = torch.randn(4, 1, 4, 4)
        sigma = fn.sigma[152]
        x = z / (1+sigma**2).sqrt()
        expect = z - sigma*Epsilon()(x, torch.full((4,), 152))
        torch.testing.assert_close(fn(z, sigma), expect)

    def test_unet_and_denoising_schedule(self):
        model = network.perturbation_unet(3, 32)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 8620547)
        x, t = torch.ones(3, 1, 2, 2), torch.tensor([0, 100, 999])
        table = network.schedule("cpu")
        self.assertEqual(table.dtype, torch.float64)
        torch.testing.assert_close(table.square().sum(1), torch.ones(1000, dtype=torch.float64))
        torch.testing.assert_close(network.corrupt(x, t, 0*x, table)[:, 0, 0, 0], table[t, 0].float())
        self.assertAlmostEqual(float(table[0, 1]), .01)

    def test_training_split_and_budget(self):
        with self.assertRaises(ValueError):
            pairs.load("cifar10", "test", "cpu")
        with self.assertRaises(ValueError):
            pairs.verify_delta(torch.ones(2, 1, 5, 5), pairs.variants()["linf8"])
        self.assertEqual(len(pairs.variants()), 5)
        self.assertNotEqual(pairs.folder("mstar", False), pairs.folder("mstar", True))
        self.assertEqual(train.settings("mstar", False)["train"], 2334)
        self.assertEqual(train.settings("cifar10", False)["train"], 45000)
        with self.assertRaises(ValueError):
            AAOpt(Denoise(), None)

    def test_classifier_only_schedule(self):
        from advpur.research.aaopt_puriflow import transfer
        x = torch.linspace(.2, .8, 24).view(2, 3, 2, 2)
        spec = Recipe(**transfer.spec()["aaopt"])
        model = AAOpt(Denoise(), Epsilon(), spec)
        levels = []
        y = model(x, seed=3, callback=lambda i, x, g, h, t: levels.append(float(t)))
        z = model(x, seed=3)
        torch.testing.assert_close(y, z, atol=0, rtol=0)
        self.assertEqual(len(levels), 20)
        self.assertAlmostEqual(levels[0], .2)
        self.assertAlmostEqual(levels[-1], .01)
        self.assertEqual((spec.lr, spec.weight), (.02, .6))
        self.assertEqual(len(transfer.METHODS), 28)
        with self.assertRaises(ValueError):
            Recipe(t_min=0.)
