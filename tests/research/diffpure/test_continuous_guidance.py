"""Check training margins, the outer derivative and the per-pixel edit bound."""
import unittest
from unittest.mock import patch

import torch

from advpur.research.diffpure import continuous_guidance as cg
from advpur.research.diffpure.guidance_shrinkage import shrink_edit


class TestContinuous(unittest.TestCase):
    def test_tied_reference_leaves_endpoint_unchanged(self):
        z = torch.tensor([.1, .2, .5]).reshape(3, 1, 1, 1)
        proposed = 1 - z
        scores = torch.tensor([[.2, .2], [.1, .15], [-10., 10.]], requires_grad=True)
        out, weights = shrink_edit(scores, z, proposed)
        torch.testing.assert_close(out[0], z[0])
        torch.testing.assert_close(weights[[0, 2]], torch.tensor([0., 1.]))
        self.assertTrue(((out >= z) & (out <= proposed)).all())
        grad = torch.autograd.grad(out.sum(), scores)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad[1].abs().sum()), 0)

    def test_dynamic_margin_matches_exhaustive_witnesses(self):
        gen = torch.Generator().manual_seed(151)
        x = torch.rand(131, 5, generator=gen, dtype=torch.double)
        w = torch.randn(6, 5, generator=gen, dtype=x.dtype, requires_grad=True)
        labels = torch.arange(len(x)) % 3
        loss, margin = cg.train_loss(x, labels, w, w.detach(), labels * 2, 2)
        values = []
        for label in range(3):
            rivals = []
            for j in range(len(w)):
                if j // 2 == label:
                    continue
                diff = w[2*label:2*label+2] - w[j]
                rivals.append((x @ diff.T - 8/255 * diff.abs().sum(1)).amax(1))
            values.append(torch.stack(rivals).amin(0))
        expected = torch.stack(values, 1)[torch.arange(len(x)), labels]
        torch.testing.assert_close(margin, expected)
        objective = .1 * torch.nn.functional.softplus((.3 - expected) / .1).mean()
        torch.testing.assert_close(torch.autograd.grad(loss, w)[0], torch.autograd.grad(objective, w)[0])

    @staticmethod
    def encode(_, image):
        a, b = image.flatten(1).unbind(1)
        return [torch.stack((a**2, a*b, b.sin()), 1)], torch.stack((a-b, b*b), 1)

    @patch.object(cg, "encode", new=encode.__func__)
    def test_edit_gradients_and_no_grad_replay(self):
        centers = torch.tensor([[.3, .7, .2], [.9, .2, .4]])
        model = cg.Continuous(None, torch.nn.Flatten(), centers)
        x = torch.tensor([[[[.52, .47]]]], requires_grad=True)
        z = torch.tensor([[[[.29, .72]]]], requires_grad=True)
        edited = model.edit(x, z)
        dx, dz = torch.autograd.grad(edited.sum(), (x, z))
        self.assertGreater(float(dx.abs().max()), 1e-4)
        with torch.no_grad():
            torch.testing.assert_close(model.edit(x, z), edited)
            self.assertLessEqual(float((edited - z).abs().max()), 6/255 + 1e-6)
            for i, grad in enumerate((dx, dz)):
                for j in range(grad.numel()):
                    step = torch.zeros_like(grad)
                    step.flatten()[j] = .0005
                    a, b = (step, 0) if i == 0 else (0, step)
                    fd = (model.edit(x+a, z+b) - model.edit(x-a, z-b)).sum() / .001
                    torch.testing.assert_close(grad.flatten()[j], fd, atol=.0005, rtol=.002)
