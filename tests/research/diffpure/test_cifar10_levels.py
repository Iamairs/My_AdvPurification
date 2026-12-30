"""CPU fixtures for the 50k VP sweep. These are not empirical observations."""
from __future__ import annotations

import unittest

import torch

from advpur.research.diffpure.cifar10_readout.levels import fit


class FitTests(unittest.TestCase):
    def test_pretrained_only_and_full_train(self):
        cfg = fit.config()
        self.assertEqual(cfg["diffusion"]["backend"], "score_sde")
        self.assertEqual(cfg["cifar_levels"]["train_splits"], ["train", "val"])
        self.assertEqual(cfg["cifar_levels"]["train_count"], 50000)
        keys = [fit.name(*key) for key in fit.pairs(cfg)]
        self.assertEqual(len(keys), 12)
        self.assertEqual(len(set(keys)), 12)
        self.assertIn("q100_e180", keys)
        self.assertIn("q100_e100", keys)
        self.assertNotEqual(fit.root(cfg), fit.p.output(cfg))

    def test_streamed_regression_matches_old_code_on_cpu(self):
        rng = torch.Generator().manual_seed(89012)
        x = torch.randn(23, 1024, generator=rng)
        y = torch.randn(23, 512, generator=rng)
        opt = dict(fit.config()["cifar_readout"]["readout"], epochs=2, batch=9)
        left, trace = fit.regress(x, y, opt)
        right, expected = fit.readout.regress(x, y, opt)
        self.assertEqual(trace, expected)
        torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fit.regress(x, y*0, opt)
        with self.assertRaises(ValueError):
            fit.regress(x[:, 1:], y, opt)

    def test_noise_extension_keeps_exact_prefix(self):
        cfg = fit.config()
        n = cfg["cifar_readout"]["train_count"]
        params = cfg["cifar_readout"]["readout"]
        shape = torch.empty(n+14, 3, 3, 3)
        z = fit.noise(cfg, shape, "cpu")
        prev = fit.readout.fields(shape[:n], params["noise_seed"], params["noise_batch"], "cpu")
        torch.testing.assert_close(z[:n], prev, rtol=0, atol=0)
        self.assertFalse(torch.equal(z[:14], z[n:]))

    def test_readers_cannot_be_swapped_across_datasets_or_conditions(self):
        cfg = fit.config()
        a = fit.identity(cfg, {"dataset": "foo"}, 100, 100)
        b = fit.identity(cfg, {"dataset": "foo"}, 100, 180)
        c = fit.identity(cfg, {"dataset": "bar"}, 100, 100)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
