"""Synthetic checks for the linear MSTAR spatial and paired-direction pilot."""
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import numpy as np

import torch

from advpur.research.diffpure.mstar_linear.spatial import evidence as ev, fit, gate, protocol as proto
from advpur.research.diffpure.mstar_linear.spatial import audit, bands, errors, evaluation, feasible, summary, symmetry
from advpur.research.diffpure.mstar_linear.spatial import reverse as rev
from advpur.research.diffpure.mstar_linear.spatial import highlights
from advpur.research.diffpure.mstar_linear import resources
from advpur.common.artifacts import atomic_json, file_hash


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


class SpatialSymmetryTests(unittest.TestCase):
    def test_orientation_members_are_distinct_and_round_trip_exactly(self):
        x = torch.arange(25).reshape(1, 1, 5, 5)
        views = [symmetry.transform(x, i) for i in range(8)]
        self.assertEqual(len({tuple(v.flatten().tolist()) for v in views}), 8)
        self.assertTrue(torch.equal(views[6], x.flip(-2)))
        for i, view in enumerate(views):
            self.assertTrue(torch.equal(symmetry.transform(view, i, inverse=True), x))
        with self.assertRaisesRegex(ValueError, "square"):
            symmetry.transform(x[..., 1:], 0)

    def test_average_transforms_all_fields_and_retains_input_gradients(self):
        x, z = fixture()
        x.requires_grad_()
        refs = (z.roll(1, -1), z.roll(-2, -2))
        def render(v, w, fields):
            return v+.04*w-.02*fields[0]+.03*fields[1]
        views = symmetry.aligned(render, x, z, refs)
        expected = render(x, z, refs)
        torch.testing.assert_close(views, expected.expand_as(views))
        mean = symmetry.reduce_views(x, views)["d4"]
        torch.testing.assert_close(mean, expected)
        mean.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        with self.assertRaisesRegex(ValueError, "random fields"):
            symmetry.aligned(render, x, z, refs[:1])

    def test_common_and_cancellable_error_per_image(self):
        x, z = fixture()
        x, z = x.double(), z.double()
        views = torch.stack([x+.01+.02*z, x+.01-.02*z])
        values = symmetry.decompose(views, x)
        torch.testing.assert_close(values["mean_mse"], x.new_full((len(x),), 2.55**2))
        torch.testing.assert_close(values["cancelled_mse"], (z*5.1).square().mean((1, 2, 3)))
        torch.testing.assert_close(values["member_mse"], values["mean_mse"]+values["cancelled_mse"])

    def test_gate_requires_strict_gains_and_lower_rmse_in_full_average(self):
        rows = [dict(method=k, source="resnet18", strict=v, rmse=e) for k, v, e in
                (("joint", 1, 7.), ("axes", 4, 4.), ("d4", 1, 5.))]
        self.assertFalse(symmetry.passed(rows))
        rows[-1]["strict"] = 2
        self.assertTrue(symmetry.passed(rows))
        rows[-1]["rmse"] = 7.
        self.assertFalse(symmetry.passed(rows))


class SpatialEvaluationTests(unittest.TestCase):
    def test_bright_region_does_not_select_ties_by_position(self):
        x = torch.tensor([[[[0., 1., 1., 2.]]]])
        weights = highlights.bright_weights(x, 50)
        self.assertEqual(weights.flatten().tolist(), [0., .5, .5, 1.])
        self.assertTrue(torch.equal(highlights.bright_weights(x.flip(-1), 50), weights.flip(-1)))
        self.assertTrue((highlights.bright_weights(x, 100) == 1.).all())
        with self.assertRaisesRegex(ValueError, "region"):
            highlights.bright_weights(x, 0)

    def test_bright_rmse_interval_contains_unrounded_gray_and_endpoints(self):
        clean, z = fixture()
        y = (clean+.8*z).clamp(0, 1)
        q = (255*y).round().byte()
        for percent in (1, 5, 10, 100):
            weight = highlights.bright_weights(clean, percent)
            low, high = highlights.bounds(q, clean, weight)
            actual = highlights.rms((y.double()-clean.double())*255, weight)
            self.assertTrue(((low <= actual) & (actual <= high)).all())
            self.assertTrue((high-low < 1.001).all())
        with self.assertRaisesRegex(ValueError, "rounded"):
            highlights.bounds(q.float(), clean, weight)

    def test_error_split_is_per_image_and_uses_actual_residual_not_paired_gain(self):
        before = torch.tensor([3., 2.])
        after = torch.tensor([5., 3.])
        gain = torch.tensor([-1., 0.])
        orthogonal = torch.tensor([4., 3.])
        parallel, perp = errors.split_error(before, after, gain, orthogonal)
        self.assertEqual(parallel.tolist(), [9., 0.])
        self.assertEqual(perp.tolist(), [16., 9.])
        with self.assertRaises(AssertionError):
            errors.split_error(before, after, gain+.1, orthogonal)

    def test_cross_term_detects_cancellation_between_clean_and_pair_response(self):
        before = dict(metrics={"resnet18": dict(rmse=torch.tensor([1.]))})
        track = dict(rmse=torch.tensor([1.]), error_gain=torch.tensor([0.]), residual_rms=torch.tensor([1.]),
                     orthogonal=torch.tensor([2.]), bias_gain=torch.tensor([0.]), predicted=torch.tensor([0]))
        clean = dict(rmse=torch.tensor([3.]))
        group = dict(paths={("clean", 1): clean, ("resnet18", 1): track})
        row = errors.path_energy(group, before, "resnet18", 1, "joint")
        self.assertEqual(row["twice_inner_product"], -12.)
        self.assertEqual(row["clean_perpendicular_mse"]+row["pair_perpendicular_mse"], 13.)
        self.assertEqual(row["perpendicular_mse"], 1.)
        track["orthogonal"] = torch.tensor([.01])
        with self.assertRaisesRegex(ValueError, "perpendicular"):
            errors.path_energy(group, before, "resnet18", 1, "joint")

    def test_bands_are_orthogonal_and_recover_the_original_edit(self):
        x, z = fixture()
        change = z*.02
        parts = bands.split(change)
        torch.testing.assert_close(parts.sum(1, keepdim=True), change, rtol=1.e-5, atol=1.e-7)
        torch.testing.assert_close(parts.square().sum(), change.square().sum())
        torch.testing.assert_close(bands.combine(x, parts, [1.]*4), (x+change).clamp(0, 1))
        self.assertEqual(len(bands.energies("small", change, -change, x-x)), 4)
        with self.assertRaisesRegex(ValueError, "weights"):
            bands.combine(x, parts, [1.]*2)

    def test_frequency_coefficients_use_the_sign_and_magnitude_of_the_edit(self):
        _, z = fixture()
        before = bands.split(z)
        change = -before*torch.tensor([.5, 1., 3., -.5])[None, :, None, None]
        coefs = bands.calibrate(before, change)
        self.assertEqual(coefs["lower_error"], [1., 1., 0., 0.])
        np.testing.assert_allclose(coefs["least_squares"], [2., 1., 1/3, -2.], atol=1.e-6)
        self.assertEqual(len(set(coefs["uniform"])), 1)

    def test_bounded_projection_never_increases_error_if_truth_is_feasible(self):
        x, z = fixture()
        observed = (x+rev.BUDGET*z.sign()).clamp(0, 1)
        estimate = (observed+.07*z).clamp(0, 1).requires_grad_()
        restored = feasible.project(estimate, observed)
        self.assertTrue(((restored-x).abs() <= (estimate-x).abs()+1.e-6).all())
        self.assertLessEqual(float((restored-observed).detach().abs().max()), rev.BUDGET+1.e-6)
        restored.sum().backward()
        self.assertTrue(estimate.grad.isfinite().all() and estimate.grad.norm() > 0)
        other = feasible.matched(estimate, restored, observed)
        torch.testing.assert_close((restored-observed).flatten(1).norm(dim=1),
                                   (other-observed).flatten(1).norm(dim=1))

    def test_boundary_counterfactual_uses_equal_area_and_preserves_complement(self):
        frame = torch.zeros(2, 1, 128, 128)
        moved = frame+1.
        mask = feasible.boundary(frame)
        self.assertEqual(int(mask.sum()), 2*(128**2-96**2))
        self.assertEqual(mask.sum(), mask.roll((64, 64), (-2, -1)).sum())
        a = feasible.hybrid(frame, moved, mask)
        b = feasible.hybrid(frame, moved, ~mask)
        torch.testing.assert_close(a+b, frame+moved)

    def test_recount_synthetic_registered_images_checks_source_and_weights(self):
        n = 20
        y = torch.arange(n)%10
        methods = ["input", "joint"]
        sources = ["clean", "resnet18"]
        order = dict(methods=methods, sources=sources, count=n, script=file_hash(evaluation.__file__))
        records = {}
        with TemporaryDirectory() as tmp, patch.object(proto, "RESULTS", Path(tmp)), patch.object(
                proto, "root", return_value=Path(tmp)):
            for name in methods:
                metrics, paths = {}, {}
                for source in sources:
                    attacked = source != "clean"
                    correct = name == "joint" or not attacked
                    row = {reader: y if correct else (y+1)%10 for reader in evaluation.cr.READERS}
                    row["change"] = torch.full((n,), float(attacked and correct))
                    for metric in evaluation.QUALITY:
                        score = .98 if correct else .82
                        row[metric] = torch.full((n,), 1-score if metric == "rmse" else score)
                    metrics[source] = row
                    path = dict(rmse=row["rmse"], predicted=row["resnet18"])
                    if attacked:
                        for key in ("gain", "bias_gain", "error_gain", "orthogonal", "paired_rms",
                                    "cosine", "residual_rms"):
                            path[key] = torch.zeros(n)
                    paths[source, 20] = path
                records[name] = dict(metrics=metrics, paths=paths)
                path = Path(tmp)/"dev"/(name+".pt")
                stamp = resources.save_tensor(path, dict(values=records[name], order=order, name=name))
                atomic_json(path.with_suffix(".json"), dict(order=order, name=name, sha256=stamp))
            rows = summary.write("dev", order, records, y)
            self.assertEqual(rows[-1]["strict"], n)
            self.assertEqual(set(audit.run({}, "dev")), set(methods))
            (Path(tmp)/"dev.csv").write_text("modified", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                summary.verify("dev")

    def test_bootstrap_preserves_classes_and_paired_constant_effects(self):
        ids = audit.indices(20)
        self.assertTrue(((ids%10) == np.arange(20)%10).all())
        self.assertEqual(audit.interval(np.ones(20)*3, ids), dict(delta=3., low=3., high=3.))
        with self.assertRaisesRegex(ValueError, "ten-class"):
            audit.indices(19)

    def test_shift_moves_fields_and_inverts_exactly(self):
        x = torch.arange(128*128).reshape(1, 1, 128, 128)
        moved = evaluation.shift(x, 1)
        self.assertFalse(torch.equal(x, moved))
        torch.testing.assert_close(x, evaluation.shift(moved, -1))

    def test_direction_fields_decompose_signed_perturbation(self):
        x, field = fixture()
        delta = .03*field
        result = evaluation.direction(x, x-.3*delta, delta)
        torch.testing.assert_close(result["gain"], torch.full((len(x),), -.3))
        torch.testing.assert_close(result["cosine"], -torch.ones(len(x)))
        self.assertTrue((result["orthogonal"] < 1.e-5).all())

    def test_clean_path_motion_can_hide_unremoved_attack(self):
        x, z = fixture()
        delta = z*.01
        result = evaluation.direction(x+.7*delta, x+.9*delta, delta, x)
        self.assertTrue((result["decomposition"] < 1.e-5).all())
        for name, value in (("gain", .2), ("bias_gain", .7), ("error_gain", .9)):
            torch.testing.assert_close(result[name], torch.full((len(x),), value))

    def test_strict_recovery_needs_all_four_metrics_and_original_correctness(self):
        labels = torch.tensor([1, 1, 1, 1])
        normal = {k: labels.clone() for k in evaluation.cr.READERS}
        normal["vgg19"][1] = 0
        original = {k: torch.tensor([0, 0, 1, 0]) for k in evaluation.cr.READERS}
        after = {k: labels.clone() for k in evaluation.cr.READERS}
        after["resnet18"][0] = 0
        for name in evaluation.QUALITY:
            original[name] = torch.ones(4)
            after[name] = torch.full((4,), .8 if name == "rmse" else 1.1)
        after["bright_iou"][3] = 1.
        masks = summary.masks(after, original, normal, "vgg19", labels)
        self.assertEqual(masks["eligible"].tolist(), [True, False, False, True])
        self.assertEqual(masks["strict"].tolist(), [True, False, False, False])
        self.assertEqual(masks["all_strict"].tolist(), [False]*4)

    def test_paired_changes_count_the_same_images(self):
        y = torch.arange(4)
        a = torch.tensor([True, False, True, False])
        b = torch.tensor([True, True, False, True])
        records = {s: ({m: v for m in ("resnet18", "strict", "improved", "all_correct")},
                       {m: y.float()+k for m in evaluation.QUALITY})
                   for k, (s, v) in enumerate((("paired", a), ("joint", b)))}
        row, = list(summary.comparisons(records, "resnet18", y))
        self.assertEqual((row["strict_first_only"], row["strict_second_only"]), (1, 2))
        self.assertEqual((row["better_rmse"], row["better_ssim"]), (0, 4))
