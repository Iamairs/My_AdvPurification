"""Synthetic checks for the linear MSTAR spatial and paired-direction pilot."""
from types import SimpleNamespace
import unittest

import torch

from advpur.research.diffpure.mstar_linear.spatial import evidence as ev, fit, gate, protocol as proto
from advpur.research.diffpure.mstar_linear.spatial import reverse as rev


def fixture():
    rng = torch.Generator().manual_seed(469)
    x = torch.rand((3, 1, 16, 16), generator=rng)*.7+.15
    field = torch.randn(x.shape, generator=rng)
    return x, field


def board():
    ab = [(1., .02*(i+1)) for i in range(20)]
    return SimpleNamespace(ab=ab, inv=ab, sigma=.4, grid=list(range(19, -1, -1)),
                           start=lambda x, z: 2*x-1+.4*z)


class SpatialEvidenceTests(unittest.TestCase):
    def test_split_ids_avoid_existing_data_and_balance_labels(self):
        labels = torch.arange(10).repeat(20)
        exclude = torch.arange(0, 20)
        ids = proto.sample(labels, 17, exclude=exclude)
        self.assertEqual(len(set(ids.tolist())), 100)
        self.assertTrue(torch.equal(labels[ids], torch.arange(10).repeat(10)))
        self.assertTrue(torch.equal(ids, proto.sample(labels, 17, exclude=exclude)))
        self.assertFalse(set(ids.tolist()) & set(exclude.tolist()))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            proto.sample(labels, 17, per_class=21)

    def test_signed_structure_is_local_and_respects_horizontal_reflection(self):
        x, _ = fixture()
        high = ev.structure(x)
        self.assertEqual(high.shape, (3, 9, 16, 16))
        mirrored = ev.structure(x.flip(-1)).flip(-1)
        mirrored[:, 3:6] *= -1
        torch.testing.assert_close(high, mirrored, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(ev.structure(torch.ones_like(x))[:, 3:], torch.zeros_like(high[:, 3:]))
        self.assertTrue(ev.descriptor(x).isfinite().all())

    def test_ridge_fit_recovers_shared_pixel_rule_without_targets_at_query_time(self):
        x, _ = fixture()
        y = .5*x-.2
        ids = ev.locations(x)
        model = ev.ridge(ev.gather(x, ids), ev.gather(y, ids))
        fit_values = ev.apply_map(x, model)
        torch.testing.assert_close(fit_values, y, rtol=0, atol=5.e-5)
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            ev.gather(x, ids[:1])

    def test_disagreement_downweights_repeated_estimates_and_gradients_propagate(self):
        x, _ = fixture()
        x.requires_grad_()
        c = ev.descriptor(x).shape[1]
        calibration = dict(map=(torch.eye(ev.CHANNELS, c), torch.zeros(ev.CHANNELS)),
                           variance=torch.full((ev.CHANNELS,), .01))
        zero, _, trust = ev.predict(x, (x, x), calibration)
        torch.testing.assert_close(zero, torch.zeros_like(zero))
        torch.testing.assert_close(trust, torch.ones_like(trust))
        changed, _, trust = ev.predict(x, (.8*x, .9*x), calibration)
        self.assertTrue((trust[:, 0] < 1).all())
        changed.sum().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.norm() > 0)
        with self.assertRaisesRegex(ValueError, "independently"):
            ev.predict(x, [x], calibration)

    def test_matched_control_preserves_reference_rms_and_permutation_histogram(self):
        x, field = fixture()
        swapped = ev.shuffle(x, 4)
        self.assertFalse(torch.equal(x, swapped))
        torch.testing.assert_close(swapped.flatten(1).sort().values, x.flatten(1).sort().values)
        matched = ev.match_change(x+field, x-.03, x)
        torch.testing.assert_close((matched-x).flatten(1).norm(dim=1), torch.full((3,), .48))
        with self.assertRaisesRegex(ValueError, "grid"):
            ev.shuffle(x)

    def test_gate_requires_both_metrics_and_all_contrasts(self):
        rows = [dict(route="pgd", method=k, rmse=1., edge_rmse=.9) for k in ("raw", "same_class", "shuffled")]
        rows.append(dict(route="pgd", method="self", rmse=.8, edge_rmse=.7))
        self.assertTrue(gate.passed(rows))
        rows[1]["edge_rmse"] = .7
        self.assertFalse(gate.passed(rows))


class SpatialDirectionTests(unittest.TestCase):
    def test_pair_objective_counts_signed_projection_squared_per_sample(self):
        x, _ = fixture()
        delta = torch.ones_like(x)*.01
        gains = torch.tensor([1., -1., 0.])[:, None, None, None]
        raw = torch.cat((x, x+gains*delta)).requires_grad_()
        schedule = board()
        state = (2*raw.detach()-1)+.01
        losses = {}
        for method in rev.METHODS:
            losses[method], details = rev.loss(raw, x, x+delta, state, schedule, 2, method)
            torch.testing.assert_close(details[-2:], torch.tensor([2/3, 0.]))
        torch.testing.assert_close(losses["direction"], losses["joint"])
        torch.testing.assert_close(losses["paired"], losses["local"])
        torch.testing.assert_close(losses["direction"]-losses["paired"], torch.tensor(rev.DIRECTION_WEIGHT*2/3))
        losses["joint"].backward()
        self.assertTrue(raw.grad.isfinite().all() and raw.grad.norm() > 0)
        self.assertTrue((rev.projection(delta, delta*0) == 0).all())

    def test_perfect_pair_target_has_zero_noise_and_direction_loss(self):
        x, z = fixture()
        stacked = x.repeat(2, 1, 1, 1)
        state = stacked*2-1+.2*z.repeat(2, 1, 1, 1)
        loss, _ = rev.loss(stacked, x, x+.012, state, board(), 10, "joint")
        self.assertAlmostEqual(float(loss), 0.)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            rev.loss(stacked, x, x[:1], state, board(), 10, "local")

    def test_draws_have_same_order_and_each_time_has_one_on_path_prefix(self):
        indices, times, prefix = fit.draws(50, steps=160)
        self.assertEqual(indices.shape, (160, 4))
        for s in (slice(0, 80), slice(80, 160)):
            self.assertEqual(times[s].bincount().tolist(), [4]*20)
            self.assertEqual(times[s][prefix[s]].bincount().tolist(), [1]*20)
        with self.assertRaisesRegex(ValueError, "complete"):
            fit.draws(50, 81)

    def test_full_trajectory_step_count_and_gradients(self):
        x, z = fixture()
        x.requires_grad_()
        fake = SimpleNamespace(noise_model=lambda state, t: state*.12)
        model = rev.Update(width=8)
        visits = []
        output = rev.trajectory(fake, model, board(), x, z, rev.empty_context(x),
                                record=lambda k, v: visits.append(k))
        self.assertEqual(visits, list(range(20)))
        output.sum().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.norm() > 0)
        start = rev.trajectory(fake, model, board(), x, z, rev.empty_context(x), stop=0)
        torch.testing.assert_close(start, board().start(x, z))
        with self.assertRaisesRegex(ValueError, "prefix"):
            rev.trajectory(fake, model, board(), x, z, rev.empty_context(x), stop=20)
