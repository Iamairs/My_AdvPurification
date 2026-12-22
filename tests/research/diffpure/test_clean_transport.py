"""Small CPU checks for clean response experiments, including gradient and pairing."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
with patch.object(sys, "path", [str(ROOT / "scripts/research/diffpure"), *sys.path]):
    from audit_transport_geometry import auc
    from audit_transport_swap import permutations
    from audit_transport_vp import correction
    from fit_transport_full import inputs
    from report_transport_full import contrast
    from advpur.research.diffpure.transport_guidance import GuidedDrift


class FlatDrift(torch.nn.Module):
    def f(self, t, x):
        return torch.zeros_like(x)

    def g(self, t, x):
        return torch.ones_like(x)


class TestCleanTransport(unittest.TestCase):
    def test_signed_drift_and_field_gradient(self):
        x = torch.full((2, 1, 3, 3), .5, requires_grad=True)
        shift = -.1*x
        sde = GuidedDrift(FlatDrift(), shift, .12)
        state = (2*x-1).flatten(1)
        t = torch.tensor(.88)
        torch.testing.assert_close(sde.g(t, state), torch.ones_like(state))
        out = (state + sde.f(t, state)*.12 + 1)/2
        torch.testing.assert_close(out, (x+shift).flatten(1))
        (grad,) = torch.autograd.grad(out.sum(), x)
        torch.testing.assert_close(grad, torch.full_like(x, .9))

    def test_explicit_residual_sign_and_units(self):
        x = torch.zeros(1, 1, 128, 128)
        q = torch.zeros(1, 5, 32, 32)
        q[:, -1] = 2
        q.requires_grad_()
        fake = (lambda f: torch.zeros_like(q), 0, 1, 0, 1)
        edit = correction({("predict", 6101): fake}, x, q)
        torch.testing.assert_close(edit, torch.full_like(x, -2/255))
        grad = torch.autograd.grad(edit.sum(), q)[0]
        self.assertTrue((grad[:, -1] < 0).all())
        self.assertEqual(grad[:, :-1].count_nonzero().item(), 0)

    def test_channels(self):
        image = torch.zeros(1, 6, 32, 32)
        q = torch.rand(1, 5, 32, 32)
        for name in ("input", "predict"):
            torch.testing.assert_close(inputs(name, image, q), image)
        torch.testing.assert_close(inputs("single", image, q)[:, 6:], q[:, -1:])
        torch.testing.assert_close(inputs("full", image, q)[:, 6:], q)

    def test_no_self_pairs(self):
        labels = np.repeat(np.arange(4), [7, 5, 4, 3])
        pairs = permutations(labels)
        for key, p in pairs.items():
            np.testing.assert_array_equal(np.sort(p), np.arange(len(labels)))
            self.assertFalse(np.any(p == np.arange(len(labels))))
            self.assertTrue(np.all((labels[p] == labels) == (key == "within")))

    def test_contrast_counts_and_ties(self):
        hit = np.array([True, True, False, True])
        baseline = np.array([False, True, True, False])
        row = contrast("test", "clean", "full", "ddim", hit, baseline)
        self.assertEqual((row["saved"], row["harmed"], row["delta_pp"]), (2, 1, 25.))
        self.assertEqual(auc([1, 1], [1, 1]), .5)
        self.assertEqual(auc([1, 1], [2, 2]), 1.)
