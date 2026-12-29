"""Synthetic tests for paired margin measurements and the local correction control."""
import unittest

import torch

from advpur.research.diffpure.mstar_linear import first_bias as fb, first_controls as ctl
from advpur.research.diffpure.mstar_linear import first_geometry as fg, first_local as local
from scripts.research.diffpure.mstar_linear import response_first as response
from scripts.research.diffpure.mstar_linear import sweep_first as sweep


class FirstGeometryTests(unittest.TestCase):
    def test_average_zero_crossing_is_calibrated_on_the_supplied_gain(self):
        levels = sweep.strengths(.1, .2, -.25)
        self.assertAlmostEqual(levels["train_zero"], .16)
        self.assertAlmostEqual(1+levels["train_zero"]/.2*(-.25-1), 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            sweep.strengths(.18, .20, -.25)
        with self.assertRaisesRegex(ValueError, "negative"):
            sweep.strengths(.1, .2, .01)

    def test_feature_recalibration_uses_training_means_and_scales_only(self):
        x = torch.tensor([[1., 2.], [2., 4.], [3., 8.]])
        reference = x*torch.tensor([3., 4.])+6
        queries = torch.tensor([[.5, 10.]])
        views = sweep.align(x, reference, queries)
        torch.testing.assert_close(views["scaled"], torch.tensor([[7.5, 46.]]))
        torch.testing.assert_close(views["centered"], queries+reference.mean(0)-x.mean(0))
        torch.testing.assert_close(views["fc"], queries)

    def test_bias_transport_identity_and_proxy_error_before_clipping(self):
        original = torch.full((3, 1, 2, 2), .45)
        contaminated = original+.03
        view = lambda x: .6-.3*x
        torch.testing.assert_close(fb.transport(view(contaminated), contaminated, view(contaminated)), contaminated)
        ideal = fb.transport(view(contaminated), original, view(original))
        torch.testing.assert_close(ideal, original-.009)
        proxy = original-.01
        corrected = fb.transport(view(contaminated), proxy, view(proxy))
        torch.testing.assert_close(corrected-ideal, (proxy-original)-(view(proxy)-view(original)))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            fb.transport(contaminated, original[:1], original)

    def test_flip_parallel_preserves_norm_and_orthogonal_part(self):
        d = torch.tensor([[3., 4.], [0., 1.]])
        r = torch.tensor([[-1., -3.], [2., 5.]])
        gain, parts = fb.separate(d, r)
        torch.testing.assert_close(gain, torch.tensor([-.6, 5.], dtype=torch.double))
        torch.testing.assert_close(parts["parallel"]+parts["orthogonal"], r)
        torch.testing.assert_close((d*parts["orthogonal"]).sum(1), torch.zeros(2))
        torch.testing.assert_close(parts["flip_parallel"].norm(dim=1), r.norm(dim=1))
        torch.testing.assert_close((parts["flip_parallel"]*d).sum(1), -(r*d).sum(1))
        with self.assertRaisesRegex(ValueError, "valid paired"):
            fb.separate(d*0, r)

    def test_clean_bias_control_preserves_the_response_and_scales_each_direction(self):
        x = torch.full((2, 1, 1, 2), .4)
        a = x+torch.tensor([.1, 0.])
        offset = torch.tensor([.15, .2])
        d = torch.tensor([[0., .05], [-.2, 0.]]).reshape_as(x)
        controls = ctl.remove_bias(x, a, x+offset, x+offset+d)
        torch.testing.assert_close(controls["response"], x+d)
        torch.testing.assert_close(controls["negated"], x-d)
        for output in controls.values():
            torch.testing.assert_close((output-x).flatten(1).norm(dim=1), torch.tensor([.05, .2]))
        self.assertTrue((controls["original_direction"][:, 0, 0, 0] > .4).all())
        with self.assertRaisesRegex(ValueError, "Missing"):
            ctl.remove_bias(x, x, x, x)

    def test_identity_only_compares_same_class_and_excludes_ties(self):
        gallery = torch.tensor([[1.], [5.], [2.], [8.]])
        query = torch.tensor([[2.], [3.], [8.], [9.]])
        labels = torch.tensor([0, 0, 1, 1])
        self.assertEqual(ctl.identity_hits(gallery, query, labels).tolist(), [True, False, False, True])
        with self.assertRaisesRegex(ValueError, "alternatives"):
            ctl.identity_hits(gallery, query, torch.arange(4))

    def test_common_margin_uses_intersection_and_correct_position_in_filtered_vectors(self):
        y = torch.zeros(3, dtype=torch.long)
        a = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
        b = torch.tensor([[0., 1.], [1., 0.], [1., 0.]])
        c = torch.tensor([[1., 0.], [1., 0.], [1., 2.]])
        rows = ctl.common_margins(dict(a=(a, c), b=(b, a)), y)
        self.assertEqual([(r["n"], r["crossed"], r["median_fraction"]) for r in rows],
                         [(1, 1, 2.), (1, 0, 0.)])

    def test_blur_preserves_constant_levels_and_reflection_symmetry(self):
        x = torch.full((1, 1, 17, 17), .36)
        for width in (1, 2):
            torch.testing.assert_close(ctl.blur(x, width), x)
            impulse = torch.zeros_like(x)
            impulse[0, 0, 8, 8] = 1.
            output = ctl.blur(impulse, width)
            torch.testing.assert_close(output.flip(2), output)
            torch.testing.assert_close(output.sum(), torch.tensor(1.))

    def test_directional_controls_match_length_and_keep_interpolations_in_range(self):
        rng = torch.Generator().manual_seed(95)
        x = torch.rand((20, 1, 5, 5), generator=rng)*.8+.1
        labels = torch.arange(10).repeat(2)
        for v in response.matched_directions(x, x+.01, labels).values():
            self.assertTrue(0 <= v.min() <= v.max() <= 1)
            torch.testing.assert_close((v-x).flatten(1).norm(dim=1), torch.full((20,), .05))
        result = response.project(x, -x*.25)
        self.assertEqual(result["negative"], 20)
        self.assertAlmostEqual(result["mean"], -.25)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            response.project(x-x, x)

    def test_dual_pixel_probe_matches_primal_classifier(self):
        x = torch.rand((30, 1, 4, 4), generator=torch.Generator().manual_seed(55))
        labels = torch.arange(10).repeat(3)
        score = response.pixel_probe(x, labels, {"a": x[:2]})["a"]
        expected = fg.scores(fg.fit(x.flatten(1), labels), x[:2].flatten(1))
        torch.testing.assert_close(score, expected)

    def test_paired_pressure_counts_crossings_against_every_rival(self):
        y = torch.tensor([0, 1, 1, 0])
        clean = torch.tensor([[3., 2., 0.], [1., 4., 3.], [1., 4., 3.], [1., 2., 3.]])
        attacked = torch.tensor([[3., 2., 6.], [1., 4., 3.5], [1., 4., 4.], [4., 1., 0.]])
        ok, ratio = fg.pressure(clean, attacked, y)
        self.assertEqual(ok.tolist(), [True, True, True, False])
        torch.testing.assert_close(ratio, torch.tensor([2., .5, 1.]))
        torch.testing.assert_close(fg.pressure(clean*3+2, attacked*3+5, y)[1], ratio)

    def test_swaps_match_norm_per_image_without_reversing_directions(self):
        left = torch.tensor([[0., 3.], [2., 0.], [0., 0.]])
        right = torch.tensor([[4., 0.], [0., -1.], [9., 0.]])
        for shape in ((3, 2), (3, 1, 1, 2)):
            a, b = fg.equal_length(left.reshape(shape), right.reshape(shape))
            self.assertEqual(a.flatten(1).tolist(), [[0., 3.], [1., 0.], [0., 0.]])
            self.assertEqual(b.flatten(1).tolist(), [[3., 0.], [0., -1.], [0., 0.]])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            fg.equal_length(left, right[:2])

    def test_balanced_training_subset_and_linear_scores(self):
        y = torch.arange(10).repeat(52)
        ids = fg.subset(y)
        self.assertTrue(torch.equal(ids, fg.subset(y)))
        self.assertEqual(len(set(ids.tolist())), 500)
        self.assertEqual(y[ids].bincount().tolist(), [50]*10)
        with self.assertRaisesRegex(ValueError, "Too few"):
            fg.subset(y[40:])
        x = torch.nn.functional.one_hot(y[ids], 10).float()
        x = torch.cat([x, torch.ones((len(x), 1))], 1)
        model = fg.fit(x, y[ids])
        scores = fg.scores(model, x)
        self.assertEqual(fg.count(scores, y[ids]), 500)
        torch.testing.assert_close(fg.scores(model, .5*(x+x.flip(0))), .5*(scores+scores.flip(0)))

    def test_local_features_use_no_position_or_class_and_fit_the_sign_of_correction(self):
        rng = torch.Generator().manual_seed(43)
        x = torch.rand((6, 1, 16, 16), generator=rng)*.6+.2
        features = local.local_stats(x)
        self.assertEqual(features.shape, (6, 7, 16, 16))
        torch.testing.assert_close(local.local_stats(x.flip(3)), features.flip(3), atol=2e-6, rtol=2e-5)
        y = x+.03
        fitted = local.train_filters(x, y, x, x, "cpu")
        self.assertEqual(set(fitted), {"raw_local", "with_first"})
        z = local.correct(y, torch.cat((local.local_stats(y), features), 1), fitted["with_first"])
        self.assertTrue((local.rms(z-x) < local.rms(y-x)).all())
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            local.train_filters(x, y[1:], x, x, "cpu")
