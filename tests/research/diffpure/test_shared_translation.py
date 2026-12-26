import unittest

import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.diffpure.shared_restore import translation as tr


class SmallStride(nn.Module):
    """The retained phase is deliberately different for every shift modulo 16."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(1, 1, 3, 1, 1), nn.Conv2d(1, 1, 1))
        self.alpha, self.scale = torch.ones(8), torch.ones(())

    def estimate(self, x, *, source):
        v = self.backbone(x)[:, :, ::16, ::16]
        return F.interpolate(v, scale_factor=16, mode="nearest"), v.mean((2, 3))


class TestTranslation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(522)
        self.x = torch.rand(3, 1, 32, 32, requires_grad=True)
        self.shifts = torch.tensor([[3, -5], [16, -16], [-29, 21]])

    def test_per_sample_translation_matches_roll_in_both_directions(self):
        z = tr.translate(self.x, self.shifts)
        for sample, move, result in zip(self.x, self.shifts.tolist(), z):
            torch.testing.assert_close(result, sample.roll(move, (-2, -1)))
        torch.testing.assert_close(tr.translate(z, -self.shifts), self.x, atol=0, rtol=0)
        weights = torch.randn_like(z)
        torch.testing.assert_close(torch.autograd.grad(z, self.x, weights)[0],
                                   tr.translate(weights, -self.shifts), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            tr.translate(self.x, self.shifts[:2])
        with self.assertRaises(ValueError):
            tr.translate(self.x, self.shifts.float())

    def test_boundary_preserves_parameters_and_selects_only_spatial_layers(self):
        model = SmallStride()
        original = model.estimate(self.x, source="self")
        state = {k: v.clone() for k, v in model.state_dict().items()}
        self.assertEqual(tr.boundary(model, True), ["backbone.0"])
        self.assertEqual(model.backbone[1].padding_mode, "zeros")
        self.assertFalse(torch.equal(original[0], tr.outputs(model, self.x)[0]))
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        tr.boundary(model, False)
        torch.testing.assert_close(tr.outputs(model, self.x), original, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            tr.boundary(nn.Conv2d(1, 1, 1), True)

    def test_periodic_stride_and_full_phase_mean(self):
        model = SmallStride()
        tr.boundary(model, True)
        a = tr.outputs(model, self.x)[0]
        b = tr.outputs(model, self.x.roll((16, -16), (-2, -1)))[0]
        torch.testing.assert_close(b.roll((-16, 16), (-2, -1)), a, rtol=0, atol=0)
        single = self.x[:1]
        delta = (3, -5)
        full = tr.mean_over_phases(model, single, batch=16)
        moved = tr.mean_over_phases(model, single.roll(delta, (-2, -1)), batch=15)
        torch.testing.assert_close(moved.roll((-3, 5), (-2, -1)), full)
        self.assertGreater(float(torch.autograd.grad(full.square().mean(), self.x)[0].norm()), 0.)
        with self.assertRaises(ValueError):
            tr.mean_over_phases(model, single, batch=0)

    def test_teacher_coordinates_are_restored(self):
        base = SmallStride()
        aligned = tr.Aligned(base, self.shifts)
        image, descriptor = aligned.estimate(self.x, None, source="none")
        z, v = base.estimate(tr.translate(self.x, self.shifts), source="none")
        torch.testing.assert_close(image, tr.translate(z, -self.shifts))
        torch.testing.assert_close(descriptor, v)
        with self.assertRaises(ValueError):
            aligned.estimate(self.x, v, source="self")
        with self.assertRaises(ValueError):
            tr.outputs(base, self.x, source="early")
        with self.assertRaises(ValueError):
            tr.settings("unknown")
