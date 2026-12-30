"""CIFAR-10 research checks. CPU fixtures never enter empirical summaries."""
import unittest

import torch

from advpur.research.diffpure.cifar10_readout import inputs, protocol as p, train


class ProtocolTests(unittest.TestCase):
    def test_class_order_and_id_stability(self):
        ids = [f"sample-{j}" for j in range(40)]
        labels = [i % 10 for i in range(40)]
        a = p.select(ids, labels, 24, "salt")
        b = p.select(ids[::-1], labels[::-1], 24, "salt")
        self.assertEqual([ids[k] for k in a], [ids[::-1][k] for k in b])
        self.assertEqual([labels[k] for k in a], [j % 10 for j in range(24)])
        self.assertEqual(len(set(a)), 24)
        with self.assertRaises(ValueError):
            p.select([ids[1]]+ids[1:], labels, 24, "salt")
        with self.assertRaises(ValueError):
            p.select(ids, [0]*40, 20, "salt")

    def test_supervise_rgb_without_variance(self):
        x = torch.zeros((2, 6, 8, 8), requires_grad=True)
        eps = torch.ones((2, 3, 8, 8))
        loss = train.loss_rgb(x, eps)
        self.assertAlmostEqual(float(loss.detach()), 1.)
        loss.backward()
        self.assertTrue((x.grad[:, :3] < 0).all())
        self.assertEqual(float(x.grad[:, 3:].abs().max()), 0.)
        with self.assertRaises(ValueError):
            train.loss_rgb(x[:, :3], eps)

    def test_match_training_budget_and_native_image_size(self):
        cfg = p.config()
        rgb = cfg["cifar_readout"]["rgb_model"]
        self.assertEqual([rgb["image_size"] // r for r in rgb["attention_resolutions"]], [8, 16])
        self.assertEqual(cfg["dataset"]["channels"], 3)
        self.assertEqual(cfg["classifier"]["in_channels"], 3)
        self.assertEqual(cfg["cifar_readout"]["prior"]["steps"], 25000)

    def test_archive_checks_preserve_unchanged_inputs_and_reject_invalid_pixels(self):
        x = torch.full((2, 3, 32, 32), .5)
        y = x.clone()
        y[0, 1, 4, 6] += 8/255
        self.assertEqual(inputs.check(y, x)["zero"], 1)
        y[0, 1, 4, 6] += 1/255
        with self.assertRaises(ValueError):
            inputs.check(y, x)
        with self.assertRaises(ValueError):
            inputs.check(x.half(), x)
        with self.assertRaises(ValueError):
            inputs.check(x*float("nan"), x)
        self.assertEqual(inputs.portable({"root": "q", "split": "test"}), {"split": "test"})

    def test_train_test_cutoff(self):
        cfg = p.config()
        test = p.Samples(torch.zeros(1), torch.zeros(1), ["test/x"], [0], {"split": "test"}, [])
        with self.assertRaises(ValueError):
            train.identity(cfg, test)
        with self.assertRaises(ValueError):
            inputs.fixed(None, test, "train10", 10, 1, "cpu", 1)
        self.assertEqual(inputs.recipe(20)["step_size"], 2/255)
