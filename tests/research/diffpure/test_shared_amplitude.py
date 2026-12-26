import unittest

import torch

from advpur.research.diffpure.shared_restore import amplitude as amp


class TestAmplitude(unittest.TestCase):
    def test_schedule_does_not_change_any_other_rng(self):
        state = torch.random.get_rng_state()
        a = amp.scales("mixed", 6000)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(a, amp.scales("both", 6000)))
        self.assertTrue((a[:, [0, 1, 2, 4, 6]] == 1).all())
        self.assertEqual(set(a[:, 3::2].unique().tolist()), set(amp.LEVELS))
        self.assertTrue((amp.scales("interval", 6000) == 1).all())
        with self.assertRaises(ValueError):
            amp.scales("unknown", 1)

    def test_training_input_uses_only_the_paired_segment(self):
        rng = torch.Generator().manual_seed(7)
        c = torch.rand(8, 1, 32, 32, generator=rng)
        x = torch.rand(8, 1, 32, 32, generator=rng)
        s = amp.scales("mixed", 1)[0]
        u = amp.attenuate(x, c, s)
        torch.testing.assert_close(u[::2], x[::2], rtol=0, atol=0)
        torch.testing.assert_close(u-c, s*(x-c), rtol=0, atol=1e-7)
        self.assertTrue((u >= torch.minimum(x, c)).all())
        self.assertTrue((u <= torch.maximum(x, c)).all())
        with self.assertRaises(ValueError):
            amp.attenuate(x, c, s[:1])

    def test_only_overshoot_and_wrong_sign_are_penalized(self):
        x = torch.full((6, 1, 1, 1), .5, dtype=torch.float64)
        r = 8/255
        c = x+r*x.new_tensor([.5, .5, -.5, -.5, 0, -.5]).reshape_as(x)
        z = (x+r*x.new_tensor([.25, .75, .25, -.75, -.25, -.25]).reshape_as(x)).requires_grad_(True)
        s = torch.ones_like(x)
        val = amp.interval_loss(x, z, c, s)
        self.assertAlmostEqual(val.item(), 4*(.25**2)/6)
        g = torch.autograd.grad(val, z)[0]
        self.assertEqual(g.sign().flatten().tolist(), [0, 1, 1, -1, -1, 0])
        self.assertAlmostEqual(amp.interval_loss(x, z, c, s*.25).item(), 4*val.item())
        self.assertEqual(amp.interval_loss(x, c, c, s).item(), 0.)
        with self.assertRaises(ValueError):
            amp.interval_loss(x, c, c, s, floor=0.)

    def test_same_restoration_is_used_in_the_additional_cost(self):
        from tests.research.diffpure.test_shared_translation import SmallStride
        model = SmallStride()
        x = torch.rand(2, 1, 32, 32, requires_grad=True)
        move = torch.tensor([[3, -5], [16, -16]])
        wrapper = amp.TrainingPair(model, move)
        z, v = wrapper.estimate(x, None, source="self")
        self.assertIs(z, wrapper.restored)
        expected = amp.translation.Aligned(model, move).estimate(x, None, source="self")
        torch.testing.assert_close((z, v), expected, atol=0, rtol=0)
        grad = torch.autograd.grad(amp.interval_loss(x, z, x, x.new_ones(2, 1, 1, 1)), x)[0]
        self.assertGreater(float(grad.norm()), 0.)
