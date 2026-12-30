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


class ObservationTests(unittest.TestCase):
    def setUp(self):
        from advpur.common.models.upstream import guided_package
        from advpur.research.diffpure.cifar10_readout import observation as obs
        from advpur.research.diffpure.mstar_linear import readout

        class RGB(torch.nn.Module):
            def forward(self, image, t):
                return .1*image + t[:, None, None, None].float()/1000

        self.obs = obs
        _, factory = guided_package()
        process = factory.create_gaussian_diffusion(steps=1000, noise_schedule="linear", learn_sigma=False)
        conf = {"diffusion": {"model": {"in_channels": 3, "image_size": 32}}}
        self.pur = readout.sampler(RGB(), process, conf, 180)
        rng = torch.Generator().manual_seed(81)
        self.x = torch.rand((2, 3, 32, 32), generator=rng)
        self.z = torch.randn(self.x.shape, generator=rng)

    def test_vp_time_inverts_discrete_schedule(self):
        from advpur.research.diffpure.cifar10_readout import prior
        a = torch.tensor(self.pur.process.alphas_cumprod[:180], dtype=torch.double)
        t = prior.vp_time(a)
        torch.testing.assert_close((-.1*t-9.95*t.square()).exp(), a, atol=1.e-14, rtol=0)
        self.assertTrue((t[1:] > t[:-1]).all())
        self.assertTrue(0 < t[0] < t[-1] < 1.)
        with self.assertRaises(ValueError):
            prior.vp_time(torch.tensor([0., 1.]))

    def test_estimator_matches_original_and_preserves_all_rgb_derivatives(self):
        from advpur.research.diffpure.reference_mechanism.ablation import estimate
        x = self.x.requires_grad_()
        for q, e in ((0, 180), (60, 60), (100, 180), (140, 180), (180, 180)):
            before, eps = self.obs.estimate(self.pur, x, self.z, q, e)
            self.assertEqual(eps.shape, x.shape)
            expected = estimate(self.pur.process, self.pur.noise_model, x, self.z, q, e)
            torch.testing.assert_close(before.clamp(0, 1), expected, atol=0, rtol=0)
            grad, = torch.autograd.grad(before.sum(), x)
            self.assertTrue((grad.abs().sum((0, 2, 3)) > 0).all())
        with self.assertRaises(ValueError):
            self.obs.estimate(self.pur, x[:, :1], self.z[:, :1], 100, 180)

    def test_rgb_blur_keeps_channels_separate(self):
        constant = torch.zeros_like(self.x)
        constant[:, 1] = 1.
        torch.testing.assert_close(self.obs.blur_rgb(constant, 2), constant, atol=1.e-6, rtol=0)

    def test_calibration_marks_extrapolation(self):
        a = self.obs.calibrate(self.x, -.25*self.x, 1., .5)
        self.assertAlmostEqual(a["root"], .8)
        self.assertTrue(a["inside"])
        b = self.obs.calibrate(self.x, .25*self.x, 1., .5)
        self.assertFalse(b["inside"])
        with self.assertRaises(ValueError):
            self.obs.calibrate(self.x*0, self.x, 1., .5)

    def test_clean_fixture_drives_every_view_and_correction(self):
        from advpur.common.models.classifier import create_classifier
        from advpur.research.diffpure.mstar_linear import readout
        from advpur.research.diffpure.reference_mechanism import embedding, conditioned
        cfg = p.config()
        base = create_classifier(cfg["classifier"], list(range(10))).eval().requires_grad_(False)
        reg = embedding.Regression(1024)
        reader = conditioned.OrdinaryReadout(reg.encoder, reg.head, torch.zeros(1024), torch.ones(1024),
                                             torch.zeros(512), torch.ones(()))
        model = readout.LinearRestore(self.pur, base, reader, 100, 180).eval().requires_grad_(False)
        a, b = (self.obs.fg.sigma(self.pur.process, i) for i in (100, 180))
        proc = self.obs.Observation(model, dict(low=a, high=b, root=.23, mstar_coefficient=.24), self.x, "cpu")
        images, pre, pred = self.obs.observe(proc, self.x, self.z, "cpu", 2, verify=True)
        repeat, _, targets = self.obs.observe(proc, self.x, self.z, "cpu", 2, repeat=True)
        self.assertEqual(tuple(images), self.obs.VIEWS)
        self.assertEqual(set(pred), {"target", "single"})
        self.assertEqual(pre["first"].shape, self.x.shape)
        for k in repeat:
            torch.testing.assert_close(repeat[k], images[k], rtol=0, atol=0)
        for k in pred:
            torch.testing.assert_close(targets[k], pred[k], rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(images["shared_guided"], model(self.x, self.z), rtol=0, atol=0)


class AssessmentTests(unittest.TestCase):
    def test_rgb_image_measures(self):
        from advpur.research.diffpure.cifar10_readout import measure
        x = torch.rand((4, 3, 32, 32), generator=torch.Generator().manual_seed(718))
        neutral = measure.rgb_metrics(x, x)
        torch.testing.assert_close(neutral["rmse"], torch.zeros(4))
        torch.testing.assert_close(neutral["ssim"], torch.ones(4), atol=1.e-5, rtol=0)
        torch.testing.assert_close(neutral["edge_cos"], torch.ones(4))
        y = x.clone()
        y[:, 2] = 1-y[:, 2]
        self.assertTrue((measure.rgb_metrics(y, x)["ssim"] < .9).all())
        with self.assertRaises(ValueError):
            measure.rgb_metrics(x, x[:, 0])

    def test_intersections_and_reference_errors(self):
        from advpur.research.diffpure.cifar10_readout import measure
        labels = torch.arange(4)
        pred = {"ddim20": {"original": "0003"}, "shared_guided":
                {"original": "0120", "single": "0020", "target": "0100"}}
        item = (None, None, None, None, pred)
        result = measure.guidance(item, item, labels)
        self.assertEqual(result["before"], 2)
        self.assertEqual(result["reference"], 2)
        self.assertEqual(result["after"], 3)
        self.assertEqual(result["corrected"], 1)
        self.assertEqual(result["lost_to_target"], 1)
        self.assertEqual(result["gained"], 2)

    def test_edit_comparison_uses_matching_uncorrected_image(self):
        from advpur.research.diffpure.cifar10_readout import measure
        x = torch.rand((2, 3, 32, 32), generator=torch.Generator().manual_seed(281))
        z = x.clone()
        z[0] = 1-z[0]
        images = {"ddim20": z, "shared_guided": x, "raw": x}
        preds = {"ddim20": {"original": "11"}, "shared_guided": {"original": "01"}}
        result = measure.correction_effect(({"raw": x},), (images, None, None, None, preds), torch.arange(2))
        self.assertEqual(result["gains_joint"], 1)
        self.assertEqual(result["better_rmse"], 1)
        self.assertLess(result["delta_rmse"], 0)
        self.assertGreater(result["delta_ssim"], 0)

    def test_integrity_and_read_only_restore(self):
        import tempfile
        from pathlib import Path
        from advpur.research.diffpure.cifar10_readout import evaluate
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            evaluate.record(path, "case", {"prior": "test"}, {"acc": 1})
            self.assertEqual(evaluate.recover(path, "case", {"prior": "test"}), {"acc": 1})
            with self.assertRaises(ValueError):
                evaluate.recover(path, "case", {"prior": "other"})
            with self.assertRaises(ValueError):
                evaluate.record(path, "case", {"prior": "test"}, {"acc": 2})

    def test_projection_drops_only_exact_zeros(self):
        from advpur.research.diffpure.cifar10_readout import measure
        delta = torch.ones(3, 3, 32, 32)
        delta[1] = 0.
        origin = {"first": torch.zeros_like(delta)}
        target = {"first": -.2*delta}
        rows = measure.projection(delta, (origin, origin), (target, target))
        self.assertEqual(rows[0]["nonzero"], 2)
        self.assertEqual(rows[0]["negative"], 2)
        self.assertAlmostEqual(rows[0]["pre_gain"], -.2)


class ComparisonTests(unittest.TestCase):
    def test_resampling_units_and_prior_pairing(self):
        import numpy as np
        from advpur.research.diffpure.cifar10_readout import report as r
        a, b, c = (r.draws(r.SEEDS[k]) for k in r.SETS)
        self.assertTrue(np.all(a % 10 == np.arange(r.N) % 10))
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(b, c)
        one = np.arange(r.N) % 7 == 0
        same = r.interval(one, b, one, c)
        self.assertEqual([same[k] for k in ("low", "points", "high")], [0., 0., 0.])
        independent = r.interval(one, a, one, c)
        self.assertLess(independent["low"], 0.)
        self.assertGreater(independent["high"], 0.)

    def test_preexisting_resnet_classifications(self):
        from advpur.research.diffpure.cifar10_readout import report as r
        info, rows = r.history()
        self.assertEqual(info["dataset"], "mstar_soc_linear_v1_20261214")
        scores = r.scores(rows)
        self.assertAlmostEqual(scores["ddim20/original"].mean(), .68)
        self.assertAlmostEqual(scores["gain_guidance"].mean(), .265)
        self.assertAlmostEqual(scores["first/probe"].mean(), 508/600)
        self.assertAlmostEqual(scores["gain_first"].mean(), .84)
        self.assertEqual(r.stage_hits(rows, "shared_guided/original").sum(axis=1).tolist(), [192,191,184])
        self.assertGreater(scores["response"].mean(), 0)
        self.assertNotIn("gain_recalibration", scores)
        self.assertTrue(all(d["eligible"] <= 600 for d in r.subset({"mstar": rows})))
        self.assertTrue(all(d["ids"] == 200 for d in r.summarized({"mstar": rows})))
        categories = r.classes({"mstar": rows})
        self.assertEqual(len(categories), 90)
        self.assertEqual(sum(v["pgd_8_255"] for v in categories if v["view"] == "shared_guided/original"), 192)

    def test_interleaved_predictions_and_validation(self):
        from advpur.research.diffpure.cifar10_readout import report as r
        self.assertTrue(r.hit(r.TRUTH).all())
        for bad in (r.TRUTH[:-1], r.TRUTH+"0", r.TRUTH.replace("2","?"), None):
            with self.assertRaises(ValueError):
                r.hit(bad)
        with self.assertRaises(ValueError):
            r.check_cifar({}, {})
        fake = {"clean": {"raw": {"original": r.TRUTH, "probe": r.TRUTH}}}
        for i, attack in enumerate(r.PRIMARY):
            code = r.TRUTH if i == 0 else "1234567890"*20
            fake[attack] = {"raw": {"original": code, "probe": code}}
        row = r.summarized({"fixture": fake})[0]
        self.assertEqual(row["all_three"], 0)
        self.assertEqual(row["clean_to_wrong"], 400)
        self.assertAlmostEqual(row["avg_pct"], 100/3, places=5)


class SensitivityTests(unittest.TestCase):
    def test_cohorts_match_and_disjoint_alternate(self):
        from advpur.research.diffpure.cifar10_readout import sensitivity as s
        y = torch.cat((torch.arange(2334)%10, torch.arange(500)%10))
        f = torch.rand((2834, 8), generator=torch.Generator().manual_seed(117))
        heads = s.train_heads(dict.fromkeys(s.STAGES, f), y)
        expected = s.m.pr.ridge(f[:500], y[:500])
        torch.testing.assert_close(heads["main500"]["first"], expected)
        torch.testing.assert_close(heads["other500"]["first"], s.m.pr.ridge(f[2334:], y[2334:]))
        torch.testing.assert_close(heads["all2334"]["first"], s.m.pr.ridge(f[:2334], y[:2334]))
        with self.assertRaises(ValueError):
            s.train_heads(dict.fromkeys(s.STAGES, f), torch.arange(2834)%10)

    def test_reference_only_changes_condition_and_requires_replay(self):
        from advpur.research.diffpure.cifar10_readout import matched
        original = p.config()["cifar_readout"]["readout"]
        new = matched.settings_of(original)
        self.assertEqual([k for k in original if new[k] != original[k]], ["condition"])
        self.assertEqual(new["condition"], 100)
        with self.assertRaises(ValueError):
            matched.settings_of(new)
        baseline = {"ddim20": {"original":"24"}, "shared_guided": {"target":"23","single":"21","original":"72"}}
        pred = dict(ddim20="24", strong_single="21", strong_target="23", strong_guided="72")
        matched.verify(pred, baseline)
        for k in pred:
            with self.assertRaises(ValueError):
                matched.verify({**pred, k:"00"}, baseline)

    def test_supplement_counts_transitions_on_paired_ids(self):
        from advpur.research.diffpure.cifar10_readout import followup as f
        truth, wrong = f.r.TRUTH, "1234567890"*20
        base = dict.fromkeys(f.r.ROUTES[:4], wrong)
        new = dict(base, clean=truth, pgd_8_255=truth, fgsm_8_255=truth)
        base["autoattack_8_255"] = truth
        row = f.contrast(new, base, f.r.draws(37))
        self.assertEqual((row["gained"], row["lost"]), (400,200))
        self.assertAlmostEqual(row["points"], 100/3, places=5)
        self.assertEqual(row["low"], row["high"])
        info = f.summary(new)
        self.assertEqual(info["clean"], 200)
        self.assertEqual(info["all_three"], 0)
        self.assertAlmostEqual(info["avg_pct"], 200/3, places=5)

    def test_clean_composition_and_common_crossings(self):
        from advpur.research.diffpure.cifar10_readout import followup as f
        _, records = f.r.history()
        row, = f.decompose({"mstar": records})
        self.assertEqual((row["clean_points"], row["attack_points"], row["total_points"]), (0.,31.,31.))
        self.assertEqual(row["common_decisions"], 465)
        self.assertEqual((row["matched_crossed"], row["strong_crossed"]), (166,11))
