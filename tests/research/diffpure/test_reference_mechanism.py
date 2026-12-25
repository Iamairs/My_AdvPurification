import unittest

import torch

from advpur.research.diffpure.reference_mechanism import denoiser, embedding, filters, regression
from advpur.research.diffpure.trajectory_readout import SemanticReference


class ReferenceMechanism(unittest.TestCase):
    def test_gaussian_reconstruction_is_samplewise(self):
        torch.manual_seed(44)
        net = denoiser.Denoiser().eval()
        x = torch.randn(2, 1, 32, 32, requires_grad=True)
        pred = net(x)
        self.assertEqual(pred.shape, x.shape)
        self.assertTrue(pred.min() > 0 and pred.max() < 1)
        torch.testing.assert_close(pred[:1], net(x[:1]))
        g, = torch.autograd.grad(pred[0].mean(), x)
        self.assertTrue(g[0].abs().sum() > 0 and g[1].abs().sum() == 0)

    def test_kernel_deletion_matches_independent_refits(self):
        gen = torch.Generator().manual_seed(9201)
        x = torch.randn(15, 1, 4, generator=gen, dtype=torch.double)
        y = torch.randn(15, 3, generator=gen, dtype=torch.double)
        m = SemanticReference([x], y)
        inv = regression.deletion_terms(m)
        remove = torch.tensor([[0, 3], [4, 2], [6, 8]])
        q = m.encode([x[:3]])
        estimated = regression.delete(m, inv, q, remove)
        for i, pair in enumerate(remove):
            ok = ~torch.isin(torch.arange(len(x)), pair)
            retained = m.anchors[ok]
            gram = m.kernel(retained, retained)
            gram.diagonal().add_(.1)
            w = torch.linalg.solve(gram, y[ok]-m.center)
            expected = m.center + m.kernel(q[i], retained) @ w
            torch.testing.assert_close(estimated[i], expected)

    def test_teacher_has_no_gradient(self):
        net = embedding.Regression(8, 3)
        x, y = torch.randn(6, 8), torch.randn(6, 3)
        loss = net.loss(x, x, y, "ema")
        loss.backward()
        self.assertTrue(all(w.grad is None for w in net.teacher.parameters()))
        self.assertTrue(all(w.grad is not None for w in net.encoder.parameters()))
        self.assertTrue(all(w.grad is not None for w in net.predictor.parameters()))
        with torch.no_grad():
            for p in net.encoder.parameters():
                p.add_(1)
        net.update_teacher(0.)
        for t, p in zip(net.teacher.parameters(), net.encoder.parameters()):
            torch.testing.assert_close(t, p)

    def test_controls_preserve_constant(self):
        x = torch.full((2, 1, 17, 17), .4)
        for name in ("median_3", "wiener_5", "gauss_1", "raw"):
            torch.testing.assert_close(filters.transform(name, None, x, None), x)

    def test_linear_intercept(self):
        x = torch.randn(18, 8)
        y = torch.full((18, 5), 1.25)
        torch.testing.assert_close(regression.ridge(x, y, x), y)
