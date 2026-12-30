"""Sanity controls for paired spatial, pooled and repeated-noise observations."""
import unittest
from types import SimpleNamespace

import torch

from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c, metrics as m


class LayerRecoveryTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(17)
        self.bank = torch.randn(10, 8, generator=rng, dtype=torch.double)
        self.x = self.bank[:6].clone()
        self.a = self.x+.1*self.x.roll(1, 0)
        self.raw = dict(train=self.bank, x=self.x, a=self.a)
        self.ys = torch.arange(6) % 2
        self.yb = torch.arange(10) % 2

    def evaluate(self, x, a, bank):
        observed = dict(x=x, a=a, x2=x, a2=a, other=x.roll(2, 0), train=bank)
        return m.four_way(self.raw, observed, self.ys, self.yb)[0]

    def test_identity_has_no_gain(self):
        result = self.evaluate(self.x, self.a, self.bank)
        self.assertLess(result["delta"].abs().max(), 1.e-12)
        self.assertTrue((result["near_gain"] == 0).all())
        torch.testing.assert_close(result["x_a"], result["dx_da"])
        torch.testing.assert_close(result["knn_x"], self.ys)

    def test_constant_shift_is_stable_without_recovery(self):
        result = self.evaluate(self.x+100, self.x+100, self.bank+100)
        for key in ("dx_da", "x_dx_centered", "x_da_centered"):
            torch.testing.assert_close(result[key], torch.ones(6, dtype=torch.double))
        self.assertTrue((result["near_gain"] < 0).all())
        self.assertTrue((result["x_da"] < .99).all())
        self.assertTrue(result["own_centered"].all())

    def test_exact_recovery_improves_both_metrics(self):
        result = self.evaluate(self.x, self.x, self.bank)
        self.assertTrue(result["both"].all())
        self.assertTrue((result["dist_x_da"] == 0).all())

    def test_peer_comparison_excludes_self_and_ties(self):
        x = torch.eye(6, dtype=torch.double)
        stats = m.compare_bank(x, x, self.ys)
        self.assertEqual(float(stats["same"].sum()), 0.)
        self.assertTrue(stats["top"].all())
        tied = torch.ones_like(x)
        self.assertFalse(m.compare_bank(tied, tied, self.ys)["top"].any())
        with self.assertRaises(ValueError):
            m.compare_bank(x, x, torch.arange(6))

    def test_spatial_permutation_is_invisible_after_pooling(self):
        x = torch.arange(1, 5, dtype=torch.double).reshape(1, 1, 2, 2)
        data = {k: {1: v, -1: v.mean((2, 3))} for k, v in (("x", x), ("a", x.flip(2, 3)))}
        pooled = m.describe(data, 1, "gap", "cpu")
        self.assertTrue(torch.equal(pooled["x"], pooled["a"]))
        maps = m.describe(data, 1, "spatial", "cpu")
        self.assertAlmostEqual(float(m.similarity(maps["x"], maps["a"])), -1.)

    def test_hotspot_moves_with_image(self):
        image = torch.zeros(2, 1, 8, 8)
        image[0, 0, 2, 6] = 1
        image[0, 0, 4, 6] = .5
        image[1] = image[0].flip(-1)
        mask = m.energy_mask(image, 4)
        self.assertEqual(mask.sum(), 4)
        self.assertTrue(mask[0, 7] and mask[1, 4])
        with self.assertRaises(ValueError):
            m.energy_mask(image, 3)

    def test_interleaved_same_class_donor_changes_id_not_field(self):
        x = torch.arange(20)
        data = dict(x=x, a=x+10, train=x, truth=x%10)
        fields = dict(main=-x, train=x, independent=x+100)
        groups = c.groups(data, fields)
        self.assertTrue(torch.equal(groups["other"][0], x.roll(10)))
        self.assertTrue(torch.equal(groups["other"][1], groups["a"][1]))
        self.assertFalse(torch.equal(groups["x2"][1], groups["a"][1]))
        data["truth"] = x
        with self.assertRaises(ValueError):
            c.groups(data, fields)

    def test_ddim_callback_never_changes_state_and_records_requested_steps(self):
        def reverse(state, denoised_fn):
            for _ in range(20):
                state = denoised_fn(state+.01)
            return state
        p = SimpleNamespace(noise_steps=120, steps=20, sampler="ddim", rounds=1,
                            sampling={"ddim_eta": 0}, _reverse=reverse,
                            process=SimpleNamespace(q_sample=lambda x, t, noise: x+noise))
        x = torch.full((3, 1, 4, 4), .5)
        seen = c.trajectory(p, x, torch.zeros_like(x), "direct", 120)
        self.assertEqual(len(seen), 5)
        for i in c.STEPS:
            torch.testing.assert_close(seen[f"direct{i:02}"], x+.005*i)
        with self.assertRaises(ValueError):
            c.trajectory(p, x, x, "direct", 180)
