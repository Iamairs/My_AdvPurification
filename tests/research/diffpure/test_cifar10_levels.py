"""CPU fixtures for the 50k VP sweep. These are not empirical observations."""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import torch

from advpur.research.diffpure.cifar10_readout.levels import chain, direction, endpoint, evaluate as ev, fit, report


class FitTests(unittest.TestCase):
    def test_pretrained_only_and_full_train(self):
        cfg = fit.config()
        self.assertEqual(cfg["diffusion"]["backend"], "score_sde")
        self.assertEqual(cfg["cifar_levels"]["train_splits"], ["train", "val"])
        self.assertEqual(cfg["cifar_levels"]["train_count"], 50000)
        keys = [fit.name(*key) for key in fit.pairs(cfg)]
        self.assertEqual(len(keys), 12)
        self.assertEqual(len(set(keys)), 12)
        self.assertIn("q100_e180", keys)
        self.assertIn("q100_e100", keys)
        self.assertNotEqual(fit.root(cfg), fit.p.output(cfg))

    def test_streamed_regression_matches_old_code_on_cpu(self):
        rng = torch.Generator().manual_seed(89012)
        x = torch.randn(23, 1024, generator=rng)
        y = torch.randn(23, 512, generator=rng)
        opt = dict(fit.config()["cifar_readout"]["readout"], epochs=2, batch=9)
        left, trace = fit.regress(x, y, opt)
        right, expected = fit.readout.regress(x, y, opt)
        self.assertEqual(trace, expected)
        torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fit.regress(x, y*0, opt)
        with self.assertRaises(ValueError):
            fit.regress(x[:, 1:], y, opt)

    def test_noise_extension_keeps_exact_prefix(self):
        cfg = fit.config()
        n = cfg["cifar_readout"]["train_count"]
        params = cfg["cifar_readout"]["readout"]
        shape = torch.empty(n+14, 3, 3, 3)
        z = fit.noise(cfg, shape, "cpu")
        prev = fit.readout.fields(shape[:n], params["noise_seed"], params["noise_batch"], "cpu")
        torch.testing.assert_close(z[:n], prev, rtol=0, atol=0)
        self.assertFalse(torch.equal(z[:14], z[n:]))

    def test_readers_cannot_be_swapped_across_datasets_or_conditions(self):
        cfg = fit.config()
        a = fit.identity(cfg, {"dataset": "foo"}, 100, 100)
        b = fit.identity(cfg, {"dataset": "foo"}, 100, 180)
        c = fit.identity(cfg, {"dataset": "bar"}, 100, 100)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)


class ToyScore(torch.nn.Module):
    def forward(self, x, t):
        return x*.05 + t[:, None, None, None]/5000.


class ToyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.normalize = torch.nn.Identity()
        self.backbone = torch.nn.Module()
        m = self.backbone
        m.conv1 = torch.nn.Conv2d(3, 4, 1)
        m.bn1, m.maxpool, m.relu = torch.nn.Identity(), torch.nn.AvgPool2d(4), torch.nn.ReLU()
        m.layer1, m.layer2, m.layer3, m.layer4 = [torch.nn.Identity() for _ in range(4)]
        m.avgpool, m.fc = torch.nn.AdaptiveAvgPool2d(1), torch.nn.Linear(4, 10)

    def forward(self, x):
        return self.backbone.fc(chain.tr.responses(self, x)[1])


class ChainTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1221)
        self.cfg = fit.config()
        self.net = ToyNet().eval().requires_grad_(False)
        self.reader = torch.nn.Linear(32, 4).eval().requires_grad_(False)
        _, factory = fit.prior.guided_package()
        process = factory.create_gaussian_diffusion(steps=1000, noise_schedule="linear", learn_sigma=False)
        shape = dict(image_size=32, in_channels=3)
        self.master = fit.readout.sampler(fit.prior.VPEpsilon(ToyScore(), process), process,
                                         {"diffusion": {"model": shape}}, 180)
        self.x = torch.rand(1, 3, 32, 32)
        self.z = torch.randn_like(self.x)

    def model(self, level):
        ddim, sde = chain.samplers(self.cfg, self.master, level)
        return chain.LevelRestore(ddim, sde, self.net, self.reader).eval()

    def test_costs_and_identical_vp_weights(self):
        for level in self.cfg["cifar_levels"]["levels"]:
            model = self.model(level)
            self.assertIs(model.purifier.model.net, model.original.rev_vpsde.model)
            self.assertEqual(model.purifier.steps, min(level, 20))
            self.assertEqual(model.original.nfe, level)
            self.assertAlmostEqual(sum(chain.strengths(model.purifier.steps)), 6.)
        with self.assertRaises(ValueError):
            self.model(13)

    @torch.no_grad()
    def test_first_is_actual_trajectory_first_and_head_mean_is_paired(self):
        model = self.model(30)
        first, features = model.features(self.x, self.z)
        negative, neg = model.observe(self.x, -self.z)
        torch.testing.assert_close(self.net.backbone.fc(features["pair"]),
                                   (self.net(first)+self.net(negative))*.5)
        torch.testing.assert_close(features["target"], (features["single"]+neg)*.5)
        model.generate(self.x, self.z, verify_first=first)
        with self.assertRaises(AssertionError):
            model.generate(self.x, -self.z, verify_first=first)
        with self.assertRaises(ValueError):
            model.generate(self.x, self.z[..., :1])

    @torch.no_grad()
    def test_brownian_replay_and_classic_classifier_boundary(self):
        model = self.model(5)
        a = model(self.x, self.z, mode="sde", entropy=16)
        b = model.original(self.x, noise=self.z, brownian_entropy=16)
        torch.testing.assert_close(a, b.clamp(0, 1), atol=0, rtol=0)
        c = model(self.x, self.z, mode="sde", entropy=17)
        self.assertGreater(float((a-c).abs().mean()), 0.)
        ev.finite_images({"a": a}, self.x.shape)
        with self.assertRaises(ValueError):
            ev.finite_images({"bad": a+1}, self.x.shape)

    @torch.no_grad()
    def test_factored_images_match_full_chains_and_references(self):
        nets = {(100, 100): self.reader, (100, 180): self.reader}
        full = self.model(180)
        images, _, anchor = ev.render_ddim(full, self.x, self.z, nets, {})
        torch.testing.assert_close(images["ddim"], chain.tr.trajectory(full.purifier, self.x, self.z)[2])
        new = self.model(100)
        views, pred, _ = ev.render_ddim(new, self.x, self.z, nets, anchor)
        torch.testing.assert_close(images["ref100"], views["gen180"], rtol=0, atol=0)
        for mode in ("ddim", "guided", "inside", "first", "single_guided", "pair_guided"):
            torch.testing.assert_close(views[mode], new(self.x, self.z, mode=mode), rtol=0, atol=0)
        self.assertLessEqual(float((views["guided"]-views["ddim"]).abs().max()), 6/255 + 2e-6)
        torch.testing.assert_close(pred["target"], anchor["target100"])

    def test_nonzero_input_gradient_on_both_generators_and_inside(self):
        checks = ev.gradient_check(self.model(5), self.x)
        self.assertEqual(set(checks), {"first", "guided", "inside", "sde_guided"})
        for item in checks.values():
            self.assertGreater(item["norm"], 0.)
            self.assertLessEqual(item["max_gap"], 1e-6)

    @torch.no_grad()
    def test_reverse_grid_does_not_change_the_reference_or_initial_state(self):
        model = self.model(50)
        first, ref = model.features(self.x, self.z)
        for steps in (5, 20, 50):
            other = model.at_steps(steps)
            self.assertIs(other.reader, model.reader)
            self.assertIs(other.purifier.model, model.purifier.model)
            self.assertEqual(other.purifier.steps, steps)
            self.assertEqual(other.purifier.noise_steps, 50)
            other.generate(self.x, self.z, verify_first=first)
            torch.testing.assert_close(other.features(self.x, self.z)[1], ref, atol=0, rtol=0)
        self.assertEqual(model.purifier.steps, 20)
        with self.assertRaises(ValueError):
            model.at_steps(51)

    def test_local_ddim_guidance_transfer_includes_recomputed_epsilon(self):
        coefficients = report.local_transfer(self.cfg["purification"]["sde"])
        alpha = np.r_[1., self.master.process.alphas_cumprod]
        for t in report.LEVELS:
            grid = (torch.linspace(0, t-1, min(t, 20)).round().long()+1).flip(0).tolist()
            rows = [r for r in coefficients if r["level"] == t]
            self.assertEqual([r["current"] for r in rows], grid[-10:])
            self.assertEqual([r["next_level"] for r in rows], grid[-10:][1:]+[0])
            self.assertAlmostEqual(sum(r["strength255"] for r in rows), 6.)
            for row in rows:
                a, b = alpha[row["current"]], alpha[row["next_level"]]
                def update(pred):
                    eps = (.17-np.sqrt(a)*pred)/np.sqrt(1-a)
                    return np.sqrt(b)*pred + np.sqrt(1-b)*eps
                step = row["strength255"]/255
                self.assertAlmostEqual((update(.3+step)-update(.3))*255, row["immediate_bound255"], places=8)
                self.assertAlmostEqual(row["coefficient"], (update(.3+step)-update(.3))/step, places=8)

    @torch.no_grad()
    def test_endpoint_ablation_reuses_the_original_correction_without_generation(self):
        model = self.model(100)
        _, target = model.features(self.x, self.z)
        expected = model.correct(self.x, target["target"])
        actual, bound, mean = endpoint.apply(self.net, self.x, target["target"], 1)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.assertLessEqual(bound, 6.001)
        self.assertGreater(mean, 0)

    def test_matched_rms_even_after_clipping(self):
        x = self.x.round()*.75
        first = (x+.02*self.z).clamp(0, 1)
        ddim = (x+.06*self.z).clamp(0, 1)
        images = direction.controls(x, first, ddim, self.z, 512)
        for key in ("blur", "noise", "shuffled", "scaled_first"):
            torch.testing.assert_close(direction.rms(images[key]-x), direction.rms(ddim-x), rtol=0, atol=1.e-7)
            self.assertLessEqual(float(images[key].max()), 1.)
            self.assertGreaterEqual(float(images[key].min()), 0.)
        with self.assertRaises(ValueError):
            direction.equal_length(x, torch.zeros_like(x), direction.rms(ddim-x))

    def test_unique_brownian_paths_and_shared_per_id_metric(self):
        plan = self.cfg["cifar_levels"]
        seeds = {ev.entropy(plan, level, tag, i) for level in plan["levels"]
                 for tag in ev.DRAWS for i in range(0, 200, plan["eval_batch"])}
        self.assertEqual(len(seeds), 44)
        with self.assertRaises(ValueError):
            ev.entropy(plan, 5, "test", 200)
        m = ev.score({"demo": self.x}, self.x, {"demo": self.x})["demo"]
        self.assertEqual(m["gap"], [0.])
        self.assertEqual(m["rmse"], [0.])
        self.assertAlmostEqual(m["ssim"][0], 1., places=5)

    def test_float_start_and_explicitly_bounded_brownian_queries_match(self):
        # Original torchsde warns for the lower FP32 neighbour of some Python t0 values.
        for level in report.LEVELS:
            start, end = 1-level/1000, 1-1.e-5
            seed = ev.entropy(self.cfg["cifar_levels"], level, "test", 0)
            def make_path():
                return ev.torchsde.BrownianInterval(t0=start, t1=end, size=(2, 12), entropy=seed)
            path, bounded = make_path(), make_path()
            a, stop = torch.linspace(start, end, 2)
            count = 0
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Should have ta>=t0 but got")
                while a < stop:
                    b = torch.min(a+.001, stop)
                    reference = bounded(max(start, float(a)), min(end, float(b)))
                    torch.testing.assert_close(path(a, b), reference, rtol=0, atol=0)
                    a = b
                    count += 1
            self.assertEqual(count, level)


class ReportTests(unittest.TestCase):
    def test_joint_improvement_is_relative_to_the_attacked_input_per_original(self):
        raw = np.tile(report.Y, (2, 4, 1))
        restored = np.tile(report.Y, (2, 3, 1))
        raw[:, 1:, :10] = 9
        raw[:, 0, :1] = 9
        scores = {k: np.full(raw.shape, .5) for k in report.MEASURES[:3]}
        out = {k: np.full(restored.shape, .3 if k == "rmse" else .7) for k in scores}
        out["edge_cos"][:, 0, 1] = .5
        rows = list(report.fidelity_vs_input(raw, scores, restored, out, report.resample(99, 32)))
        combined, pgd, fgsm, aa = rows
        self.assertEqual([row["total"] for row in rows], [1200, 400, 400, 400])
        self.assertEqual(combined["recovered"], 48)
        self.assertEqual(combined["recovered_better_all"], 46)
        self.assertEqual(pgd["better_all"], 398)
        self.assertEqual(fgsm["recovered_better_all"], aa["recovered_better_all"])
        self.assertEqual(pgd["rmse_high"], -.2)
        self.assertEqual(pgd["ssim_improved"], 400)
        with self.assertRaises(ValueError):
            list(report.fidelity_vs_input(raw, scores, restored[:1], out, report.resample(1, 16)))

    def test_intervention_uses_the_same_paired_ids_for_quality_and_classification(self):
        methods = ("first", "ddim", "noise", "blur", "shuffled", "scaled_first")
        keys = (*methods, *(key+"_guided" for key in methods), "inside100", "single100", "pair100",
                "first_single100", "inside_single100")
        good, wrong = report.Y, (report.Y+1) % 10
        predictions = {key: "".join(map(str, wrong if key == "shuffled" else good)) for key in keys}
        group = dict(pred=predictions, rms=dict.fromkeys(keys, 2.), max_gap=0.)
        measures = {k: {m: [0.5 if k == "shuffled" else .75]*report.N for m in report.MEASURES} for k in keys}
        control = dict(parent=report.old.digest({}), level=20, reference=100)
        data = {"direction_020_"+tag: dict(routes=dict.fromkeys(report.ROUTES, group)) for tag in report.DRAWS}
        data["direction_020"] = control
        quality = {"direction_020_"+tag: dict.fromkeys(report.ROUTES, measures) for tag in report.DRAWS}
        pred = {(20, k): np.tile(good, (2, 4, 1)) for k in ("first", "ddim", "ref100")}
        args = ({}, data, quality, pred, report.resample(811, 32), 20)
        rows = {row["method"]: row for row in report.intervention(*args)}
        self.assertEqual(rows["shuffled"]["delta_vs_guided"], -100.)
        self.assertEqual(rows["shuffled"]["ssim_low"], -.25)
        self.assertEqual(rows["ddim_guided"]["ssim_high"], 0.)
        group["max_gap"] = .01
        with self.assertRaises(ValueError):
            report.intervention(*args)
        group["max_gap"] = 0.
        measures["noise"]["ssim"] = [1.]
        with self.assertRaises(ValueError):
            report.intervention(*args)

    def test_resampling_counts_images_and_balances_each_class(self):
        a = report.resample(991, 128)
        np.testing.assert_allclose(a.sum(1), 1.)
        np.testing.assert_allclose(a.reshape(128, 20, 10).sum(1), .1)
        self.assertGreater(float(a.std()), 0.)

    def test_hold_out_does_not_select_using_the_scored_half(self):
        pred = {}
        for t in report.LEVELS:
            p = np.tile((report.Y+1) % 10, (2, 4, 1))
            if t in (10, 20):
                keep = np.arange(report.N)//10 % 2 == int(t == 20)
                p[:, :, keep] = report.Y[keep]
            pred[t, "first"] = p
        row, = report.held_out(pred, ("first",))
        self.assertEqual((row["for_fold0"], row["for_fold1"]), (20, 10))
        self.assertEqual(row["mean"], 0.)
        scores = {k: {m: np.full((2, 4, 200), k[0]) for m in report.MEASURES} for k in pred}
        measured, = report.held_out(pred, ("first",), scores)
        self.assertEqual(measured["rmse"], 15.)
        for a in pred.values():
            a[:] = report.Y
        row, = report.held_out(pred, ("first",))
        self.assertEqual((row["for_fold0"], row["for_fold1"]), (5, 5))
        self.assertEqual(row["mean"], 100.)

    def test_correlated_decisions_are_reduced_to_the_same_200_ids(self):
        good = np.tile(report.Y, (2, 4, 1))
        bad = good.copy()
        bad[:, 1:, :10] = (report.Y[:10]+1) % 10
        row, delta = report.contrast(
            {(20, "first"): good, (20, "ddim"): bad}, (20, "first"), (20, "ddim"))
        self.assertEqual((row["gained"], row["lost"], row["points"]), (60, 0, 5.))
        self.assertEqual((len(delta), delta.sum()), (200, 10.))
        self.assertEqual(report.summary(bad)["all_six"], 190)
        with self.assertRaises(ValueError):
            report.summary(good[:1])

    def test_quality_uses_clean_correct_attack_failed_eligibility(self):
        raw = np.ones((2, 3, 200), dtype=bool)
        raw[0, 1, :10] = False
        clean = np.ones((2, 200), dtype=bool)
        clean[0, :3] = False
        output = np.ones((2, 4, 200), dtype=bool)
        row = report.quality_row({"ssim": output.astype(float)}, output, clean, raw)
        self.assertEqual((row["eligible"], row["recovered"], row["clean_gained"]), (7, 7, 3))
        with self.assertRaises(ValueError):
            report.code("3"*201)

    def test_paired_error_keeps_signed_interaction_and_rejects_impossible_triples(self):
        # A clean-output shift of +3 and additional shift of -1 give a total shift of +2.
        x = np.full((2, 4, 200), 2.)
        x[:, 0] = 3.
        q = dict(rmse=x, gap=np.ones_like(x), ssim=np.ones_like(x))
        row = report.image_error(q)
        self.assertEqual(row["interaction"], -6.)
        self.assertEqual(row["clean_mse"]+row["gap_mse"]+row["interaction"], row["attacked_mse"])
        x[0, 1, 3] = 9.
        with self.assertRaises(ValueError):
            report.image_error(q)
