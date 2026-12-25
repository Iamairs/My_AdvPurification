import unittest
from unittest.mock import patch

import torch

from advpur.research.diffpure.reference_mechanism import ablation, denoiser, embedding, filters, regression, spectral
from advpur.research.diffpure.reference_mechanism import conditioned, fixed_correction, separate_observation
from advpur.research.diffpure.reference_mechanism import decision, feedback, image_measures, matching, mobile
from advpur.common.models.diffusion import DiffusionPurifier
from .test_trajectory_reference import Process
from .test_trajectory_schedule import Tiny
from advpur.research.diffpure.trajectory_readout import SemanticReference


class ReferenceMechanism(unittest.TestCase):
    def test_decoupled_readout_does_not_detach_the_observation(self):
        pur = DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        net, eps = Tiny(), torch.full_like(x, .12)
        class Reader(torch.nn.Module):
            def forward(self, z):
                return z[:, :2].flip(1)
        estimate = conditioned.FirstObservation(pur, net, Reader(), actual=100, condition=180)
        with patch.object(conditioned, "steer", wraps=conditioned.steer) as spy:
            out = estimate.purify(x, eps)
            self.assertEqual(spy.call_count, 10)
        with torch.no_grad():
            torch.testing.assert_close(estimate.purify(x, eps), out)
        self.assertTrue(torch.autograd.gradcheck(lambda z: estimate(z, eps), (x,)))
        self.assertTrue(torch.autograd.gradcheck(lambda z: estimate.purify(z, eps), (x,), atol=1e-5, rtol=1e-4))
        with self.assertRaises(ValueError):
            estimate.purify(x, eps, plan="wrong")

    def test_input_and_endpoint_correction_preserve_gradients_and_fix_reference(self):
        pur = DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        net, eps = Tiny(), torch.full_like(x, .12)

        class Reader(torch.nn.Module):
            def forward(self, z):
                return z[:, :2].flip(1)

        predictor = conditioned.FirstObservation(pur, net, Reader())
        for source in ("input", "endpoint"):
            def evaluate(z):
                return fixed_correction.correct_image(predictor, z, eps, source=source)
            with patch.object(predictor, "reference", wraps=predictor.reference) as calls:
                with patch.object(pur, "_reverse", wraps=pur._reverse) as reverse:
                    value = evaluate(x)
                    self.assertEqual(calls.call_count, 1)
                    self.assertEqual(reverse.call_count, int(source == "endpoint"))
            self.assertTrue(value.requires_grad)
            self.assertTrue(torch.autograd.gradcheck(evaluate, (x,), atol=1e-5, rtol=1e-4))
            with torch.no_grad():
                torch.testing.assert_close(evaluate(x), value)
            def paired(z):
                return fixed_correction.correct_image(predictor, z, eps, source=source, second_noise=-eps)
            with patch.object(predictor, "reference", wraps=predictor.reference) as calls:
                both = paired(x)
                self.assertEqual(calls.call_count, 2)
            self.assertTrue(torch.autograd.gradcheck(paired, (x,), atol=1e-5, rtol=1e-4))
            with torch.no_grad():
                torch.testing.assert_close(paired(x), both)
                torch.testing.assert_close(fixed_correction.correct_image(
                    predictor, x, eps, source=source, second_noise=eps), value)
        with self.assertRaises(ValueError):
            fixed_correction.correct_image(predictor, x, eps, source="unknown")

    def test_independent_observer_only_changes_the_guidance_target(self):
        def build():
            return DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                     dict(noise_steps=180, sampling_steps=20, sampler="ddim"))

        class Reader(torch.nn.Module):
            def forward(self, z):
                return z[:, :2].flip(1)

        x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        eps = torch.full_like(x, .12)
        observer = conditioned.FirstObservation(build(), Tiny(), Reader())
        with self.assertRaises(ValueError):
            separate_observation.SeparateObservation(observer, observer.purifier)
        generator = build()
        method = separate_observation.SeparateObservation(observer, generator)
        for paired in (False, True):
            def evaluate(z):
                return method(z, eps, paired=paired)
            with patch.object(observer, "reference", wraps=observer.reference) as calls, \
                    patch.object(generator, "_reverse", wraps=generator._reverse) as reverse, \
                    patch.object(observer.purifier, "_reverse", side_effect=AssertionError):
                output = evaluate(x)
                self.assertEqual(reverse.call_count, 1)
                self.assertEqual(calls.call_count, 2 if paired else 1)
            self.assertTrue(torch.autograd.gradcheck(evaluate, (x,), atol=1e-5, rtol=1e-4))
            with torch.no_grad():
                torch.testing.assert_close(output, evaluate(x))

    def test_ordinary_export_matches_the_trained_head(self):
        torch.manual_seed(110)
        h = torch.randn(4, 1920)
        model = embedding.Regression(1024)
        x = regression.flat(h, "4")
        center = torch.randn(512)
        scale = torch.tensor(.91)
        reader = conditioned.OrdinaryReadout(model.encoder, model.head, x.mean(0), x.std(0, unbiased=False),
                                            center, scale)
        torch.testing.assert_close(reader(h), model(embedding.standardize(x, x))*scale+center)
        self.assertNotIn("teacher", str(reader.state_dict().keys()))
        self.assertNotIn("predictor", str(reader.state_dict().keys()))

    def test_frequency_decomposition_preserves_the_edit(self):
        x = torch.randn(4, 1, 31, 32, dtype=torch.double)
        lo, hi = spectral.split_edit(x)
        torch.testing.assert_close(lo+hi, x)
        self.assertAlmostEqual(float((lo*hi).sum()), 0., places=9)
        torch.testing.assert_close(spectral.split_edit(lo)[0], lo)
        self.assertLess(float(hi.mean((2, 3)).abs().max()), 1e-10)

    def test_target_projection_and_distance_are_distinct(self):
        x = torch.zeros(3, 1, 12, 12)
        target = torch.full_like(x, .2)
        edits = target*torch.tensor([.5, 1., 3.])[:, None, None, None]
        result = spectral.toward(x, edits, target)
        torch.testing.assert_close(result["closer"], torch.tensor([1., 1., 0.]))
        torch.testing.assert_close(result["cos"], torch.ones(3, dtype=torch.double))

    def test_matched_time_preserves_the_original_noise(self):
        pur = DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        x = torch.rand(3, 1, 16, 16, requires_grad=True)
        eps = torch.randn_like(x)
        calc = lambda q, e: ablation.estimate(pur.process, pur.noise_model, x, e, q, 180)
        torch.testing.assert_close(calc(180, eps), filters.transform("dm_180", pur, x, eps), rtol=0, atol=0)
        torch.testing.assert_close(calc(0, eps), calc(0, -eps), rtol=0, atol=0)
        self.assertFalse(torch.allclose(calc(60, eps), calc(180, eps)))
        grad, = torch.autograd.grad(calc(180, eps).sum(), x)
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            calc(-1, eps)

    def test_residual_denoising_and_noise_loss_at_fixed_scale(self):
        model = ablation.NoiseEstimator()
        x = torch.rand(2, 1, 24, 24, requires_grad=True)
        eps = torch.randn_like(x)
        a = torch.tensor([.71, .62])[:, None, None, None]
        sigma = (1-a).sqrt()
        z = a.sqrt()*(2*x-1)+sigma*eps
        pred = model(z, sigma)
        unc = ((z-sigma*pred)/a.sqrt()+1)*.5
        torch.testing.assert_close(unc.clamp(0, 1), model.clean(z, a))
        torch.testing.assert_close((unc-x).square(), ((1-a)/(4*a))*(eps-pred).square())
        grad, = torch.autograd.grad(model.clean(z, a).sum(), x)
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_equalized_image_edits_are_shrunk_per_sample(self):
        x = torch.zeros(2, 1, 3, 3)
        a = torch.ones_like(x)
        b = a.clone()
        b[0, :, 1:] = 0
        b[1] = 0
        result = matching.equal_displacements(x, {"a": a, "b": b})
        torch.testing.assert_close(result["b"], b)
        torch.testing.assert_close(result["a"].flatten(1).norm(dim=1), b.flatten(1).norm(dim=1))
        self.assertTrue((result["a"] <= a).all())
        self.assertEqual(float(result["a"][1].sum()), 0)
        with self.assertRaises(ValueError):
            matching.equal_displacements(x, {"bad": a[:1]})

    def test_mobile_selection_is_stage_specific(self):
        h = torch.randn(4, 3840)
        self.assertEqual([x.size(2) for x in mobile.select(h)], [256, 512, 1024])
        torch.testing.assert_close(mobile.select(h, "4")[0].squeeze(1), h[:, 1792:])

    def test_feature_and_classification_kernel_solves_are_equivalent(self):
        torch.manual_seed(103)
        h = torch.randn(24, 11, dtype=torch.double)
        x = [torch.randn(24, 1, 7, dtype=torch.double)]
        q = [torch.randn(10, 1, 7, dtype=torch.double)]
        fc = torch.nn.Linear(11, 4).double()
        feature = SemanticReference(x, h)(q)
        torch.testing.assert_close(fc(feature), SemanticReference(x, fc(h))(q), atol=1e-11, rtol=0)

    def test_decision_subspace_includes_all_score_differences(self):
        torch.manual_seed(104)
        h = torch.randn(17, 15, dtype=torch.double, requires_grad=True)
        fc = torch.nn.Linear(15, 5).double()
        basis = decision.decision_basis(fc.weight)
        self.assertEqual(len(basis), 4)
        edited = decision.replace_residual(h, basis, h.mean(0))
        torch.testing.assert_close(edited.norm(dim=1), h.norm(dim=1))
        self.assertFalse(torch.allclose(h, edited))
        for result in (edited, decision.projected(h, basis)):
            torch.testing.assert_close(decision.centered(fc(result)), decision.centered(fc(h)))
        grad, = torch.autograd.grad(edited.square().sum(), h)
        torch.testing.assert_close(grad, 2*h)
        with self.assertRaises(ValueError):
            decision.replace_residual(h, basis, torch.zeros_like(h[0]))

    def test_pairing_excludes_self_and_other_classes(self):
        h = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 0.]])
        own, other = decision.within_class_match(h, h, torch.tensor([1, 1, 2, 2]))
        torch.testing.assert_close(own, torch.ones(4))
        torch.testing.assert_close(other, torch.tensor([0., 0., 1., 1.]))
        with self.assertRaises(ValueError):
            decision.within_class_match(h, h, torch.tensor([1, 1, 1, 2]))

    def test_exact_matching_of_injected_bound(self):
        pur = DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        dot = lambda plan: sum(c*w for c, w in zip(feedback.coefficients(pur), feedback.levels(pur, plan)))
        self.assertAlmostEqual(dot("flat"), dot("ramp_matched"))
        self.assertAlmostEqual(sum(feedback.levels(pur, "ramp")), 6.)

    def test_reference_update_uses_preceding_step(self):
        pur = DiffusionPurifier(torch.nn.Identity(), Process(), {},
                                dict(noise_steps=180, sampling_steps=20, sampler="ddim"))
        x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        net, eps = Tiny(), torch.zeros_like(x)
        def fake(net, index, image):
            return image.flatten(1).flip(1)+index
        with patch.object(feedback, "predict", fake):
            heads = list(range(20))
            for name in ("lag", "live", "post", "replay", "anchor", "ramp"):
                z, h = feedback.edit(pur, net, heads, x, eps, name)
                self.assertEqual(len(h), 20)
                expect = {"lag": 18, "live": 19, "post": 18, "replay": 18,
                          "anchor": 4.5, "ramp": 0}
                self.assertTrue(((h[-1] >= expect[name]) & (h[-1] <= expect[name]+1.)).all())
                g, = torch.autograd.grad(z.sum(), x)
                self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
            run = lambda v: feedback.edit(pur, net, heads, v, eps, "post")[0]
            self.assertTrue(torch.autograd.gradcheck(run, (x,), atol=1e-5, rtol=1e-4))

    def test_image_identity_and_translation(self):
        x = torch.rand(3, 1, 25, 25)
        same = image_measures.measures(x, x)
        for key in ("bright_iou", "ssim", "edge_cos"):
            torch.testing.assert_close(same[key], torch.ones(3))
        self.assertEqual(float(same["rmse"].max()), 0)
        moved = image_measures.measures(x.roll(2, 2), x)
        self.assertTrue((moved["ssim"] < .5).all() and (moved["bright_iou"] < .5).all())

    def test_spatial_resolution_does_not_change_the_selection(self):
        h = torch.randn(4, 1920)
        self.assertEqual(regression.flat(h, "123").shape, (4, 896))
        torch.testing.assert_close(regression.flat(h, "4"), h[:, 896:])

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
