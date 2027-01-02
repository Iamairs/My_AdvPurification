import unittest

import torch
from torch import nn

from advpur.research.aaopt.sampler import AAOpt, Recipe
from advpur.research.aaopt_puriflow import experiment as e, protocol as p


class Prior(nn.Module):
    def forward(self, image, sigma):
        return image / (1 + sigma**2)


class TestProtocol(unittest.TestCase):
    def test_pairs(self):
        plan = p.settings()
        self.assertEqual(len(plan["groups"]["aaopt"]), 5)
        self.assertEqual(p.batch(p.METHODS["puriflow"]), 16)
        self.assertEqual(p.batch(p.METHODS["aaopt"]), 8)
        self.assertEqual(p.ROUTES, ("clean", "pgd_8_255", "fgsm_8_255", "autoattack_8_255"))
        self.assertFalse(p.METHODS["puriflow"].short)
        self.assertTrue(p.METHODS["puriflow10"].short)
        self.assertEqual(p.METHODS["puriflow"].prep, p.METHODS["puriflow10"].prep)
        with self.assertRaises(ValueError):
            p.root("cifar100")
        with self.assertRaises(ValueError):
            p.identity({}, "input", "unknown", {})

    def test_observer_has_no_effect(self):
        x = torch.linspace(.1, .9, 64).view(4, 1, 4, 4)
        for mode, sign in (("zero", 1), ("zero_paper", -1)):
            model = AAOpt(Prior(), None, spec=Recipe(steps=5), mode=mode)
            ref, trace = model(x, seed=7), []
            observed = model(x, seed=7, callback=e.observe(trace, x.flip(1, 2), x, mode, model.table))
            torch.testing.assert_close(observed, ref, rtol=0, atol=0)
            traj = torch.stack(trace, dim=1)
            self.assertEqual(traj.shape, (4, 5, len(e.TRACE_KEYS)))
            cos = traj[:, 1:, e.TRACE_KEYS.index("radial_cos")]
            self.assertTrue((sign*cos > .9999).all())
            self.assertTrue((traj[:, 1:, e.TRACE_KEYS.index("learned_fraction")] < 1e-4).all())

    def test_sr_gradient(self):
        pipe = p.Pipeline("mstar", "cpu")
        x = torch.rand(2, 1, 32, 32).requires_grad_()
        y = pipe.prepare(x, "bicubic")
        grad = torch.autograd.grad(y.sum(), x)[0]
        self.assertTrue(grad.isfinite().all() and grad.abs().mean() > 0)
        self.assertIs(pipe.prepare(x, "none"), x)

    def test_real_architecture(self):
        net = p.real_x2.RealX2()
        self.assertEqual(sum(v.numel() for v in net.parameters()), 16703171)
