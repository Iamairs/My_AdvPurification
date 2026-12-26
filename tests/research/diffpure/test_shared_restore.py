import unittest
import numpy as np

import torch
from torch import nn

from advpur.common.models.diffusion import DiffusionPurifier
from advpur.research.diffpure.reference_mechanism.fixed_correction import correct_image
from advpur.research.diffpure.shared_restore.shared import SharedRestore
from advpur.research.diffpure.shared_restore import structure, fusion, cues, local, guided
from advpur.research.diffpure.shared_restore import calibration as ca, regional, interventions
from advpur.research.diffpure.shared_restore import bias, replacement
from .test_trajectory_reference import Process
from .test_trajectory_schedule import Tiny


class Noise(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.parameter = nn.Parameter(torch.tensor(.6, dtype=torch.double), requires_grad=False)

    def forward(self, x, t):
        self.calls.append(int(t[0]))
        return x*self.parameter + .01


class CountingProcess(Process):
    def q_sample(self, x, t, noise):
        if (t < 0).any() or (t >= self.num_timesteps).any():
            raise ValueError("Invalid mock time")
        return x*.7 + noise*.2

    def p_mean_variance(self, model, state, t, clip_denoised, denoised_fn=None):
        value = .97*state+.03*model(state, t)
        if denoised_fn is not None:
            value = denoised_fn(value)
        return {"pred_xstart": value.clamp(-1, 1) if clip_denoised else value}


class TestSharedRestore(unittest.TestCase):
    def setUp(self):
        class Readout(nn.Module):
            def forward(self, z):
                return z[:, :2].flip(1)
        self.noise = Noise()
        prior = DiffusionPurifier(self.noise, CountingProcess(), {},
                                  dict(noise_steps=180, sampling_steps=20, sampler="ddim", gradient_checkpointing=False))
        self.model = SharedRestore(prior, Tiny(), Readout())
        self.x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        self.field = torch.full_like(self.x, .15)

    def test_one_network_all_time_steps_and_matching_previous_equations(self):
        self.assertEqual(len([m for m in self.model.modules() if isinstance(m, Noise)]), 1)
        for paired in (True, False):
            self.noise.calls.clear()
            out = self.model(self.x, self.field, paired=paired)
            expected = [179]*(1+int(paired))+torch.linspace(0, 179, 20).round().long().flip(0).tolist()
            self.assertEqual(self.noise.calls, expected)
            target = correct_image(self.model, self.x, self.field,
                                   second_noise=-self.field if paired else None, source="endpoint")
            torch.testing.assert_close(out, target, atol=0, rtol=0)
            with torch.no_grad():
                torch.testing.assert_close(out, self.model(self.x, self.field, paired=paired))
        self.assertTrue(torch.autograd.gradcheck(lambda z: self.model(z, self.field), (self.x,), atol=1e-5))

    def test_descriptors_match_and_order_is_preserved(self):
        _, ref = self.model.observe(self.x, self.field)
        torch.testing.assert_close(self.model.reference(self.x, self.field), ref)
        with self.assertRaises(ValueError):
            self.model(self.x, self.field[:, :1])

    def test_only_the_shared_model_supplies_late_guidance(self):
        x, noise = self.x, self.field
        ref = (self.model.reference(x, noise)+self.model.reference(x, -noise))*.5
        late = fusion.late(self.model, x, noise, ref)
        self.assertTrue(torch.isfinite(torch.autograd.grad(late.sum(), x)[0]).all())
        self.assertEqual(len(self.noise.calls), 22)
        self.assertEqual(fusion.certainty(torch.zeros(1, 10)).item(), 0)
        logits = torch.tensor([[2., 1., 0.]], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: fusion.shrink(x, x+.1, z), (logits,)))

    def test_complementary_band_support_is_phase_origin_and_sign_invariant(self):
        rng = np.random.default_rng(116)
        for h, w in ((18, 19), (17, 16)):
            mag, phase = rng.random((h, w)), rng.random((h, w))*2*np.pi
            actual, mass = structure.subband_strength(mag, phase)
            for shift in (-phase, phase+.853):
                other, fraction = structure.subband_strength(mag, shift % (2*np.pi))
                np.testing.assert_allclose(actual, other, atol=1e-10)
                self.assertAlmostEqual(mass, fraction, places=11)
            with self.assertRaises(ValueError):
                structure.subband_strength(mag, 2*np.pi+phase)

    def test_regions_only_affect_their_own_error(self):
        clean = torch.rand(3, 1, 32, 32)
        support = torch.zeros_like(clean, dtype=torch.bool)
        support[:, :, 8:12, 4:8] = True
        low = structure.masks(clean, support)
        self.assertFalse((support & low).any())
        out = structure.evaluate(clean, clean, clean, support, low)
        for k in ("stable_rmse", "dark_rmse", "contrast_rmse", "detail_rmse", "displacement"):
            torch.testing.assert_close(out[k], torch.zeros(3))
        modified = torch.where(support, clean*.5, clean)
        report = structure.evaluate(modified, clean, clean, support, low)
        self.assertTrue((report["stable_rmse"] > 0).all())
        torch.testing.assert_close(report["dark_rmse"], torch.zeros(3))
        torch.testing.assert_close(structure.mean_map(clean, 5), fusion.local_mean(clean, 5))
        torch.testing.assert_close(fusion.partial_detail(clean, clean, .5), clean)

    def test_bounded_modes_match_their_cached_inputs_and_skip_unused_calls(self):
        torch.manual_seed(432)
        net = self.model.classifier
        net.backbone.conv1 = nn.Conv2d(1, 2, 1).double()
        x = torch.rand(3, 1, 19, 20, dtype=torch.double)
        eps = torch.randn_like(x)*.1
        with torch.no_grad():
            saved = cues.fields(self.model, x, eps)
            for name, calls in (("input", 0), ("low", 2), ("early", 2), ("maps", 4), ("all", 4), ("semantic", 4)):
                self.noise.calls.clear()
                head = local.SpatialReadout(name, width=4).double()
                output = local.LocalRestore(self.model, head)(x, eps)
                self.assertEqual(len(self.noise.calls), calls)
                torch.testing.assert_close(output, head(x, saved), rtol=0, atol=0)
                self.assertTrue(output.min() >= 0 and output.max() <= 1)
                self.assertLessEqual(float((output-x).abs().max()), 8/255+1e-10)
            torch.testing.assert_close(saved, cues.fields(self.model, x, -eps))
        with self.assertRaises(ValueError):
            local.SpatialReadout("unknown")

    def test_local_readout_keeps_input_and_reference_derivatives(self):
        torch.manual_seed(918)
        self.model.classifier.backbone.conv1 = nn.Conv2d(1, 2, 1).double()
        x = (.2+.6*torch.rand(1, 1, 19, 19, dtype=torch.double)).requires_grad_()
        eps = torch.randn_like(x)*.1
        head = local.SpatialReadout("all", width=4).double()
        model = local.LocalRestore(self.model, head).requires_grad_(False)
        self.assertTrue(torch.autograd.gradcheck(lambda z: model(z, eps), (x,), fast_mode=True))
        out = model(x, eps)
        with torch.no_grad():
            torch.testing.assert_close(out, model(x, eps))
        u, v = cues.early(self.model, x, eps)
        d = head(x, cues.fields(self.model, x, observed=(u, v)))
        grad_u, grad_v = torch.autograd.grad(d.sum(), (u, v))
        self.assertTrue(grad_u.abs().sum() > 0 and grad_v.abs().sum() > 0)
        self.assertEqual(local.paired_error(out, out).item(), 0)
        self.assertGreater(local.paired_error(out, x).item(), 0)

    def test_short_restoration_is_single_prior_and_differentiable(self):
        torch.manual_seed(261)
        net = self.model.classifier
        net.backbone.conv1 = nn.Conv2d(1, 2, 1).double()
        def forward(z):
            return net.backbone.fc(net.backbone.avgpool(net.backbone.conv1(z)).flatten(1))
        net.forward = forward
        x = (.2+.6*torch.rand(1, 1, 19, 19, dtype=torch.double)).requires_grad_()
        eps = .1*torch.randn_like(x)
        model = guided.ShortRestore(self.model, protect=.75, bounded=True)
        z = model(x, eps)
        self.assertEqual(self.noise.calls, [179, 179, 7])
        self.assertTrue((z-x).abs().max() <= 8/255+1e-10)
        self.assertTrue(torch.autograd.gradcheck(lambda v: model(v, eps), (x,), fast_mode=True))
        model = guided.ShortRestore(self.model, level=0)
        self.noise.calls.clear()
        out = model(x, eps)
        self.assertEqual(self.noise.calls, [179, 179])
        torch.testing.assert_close(out, model(x, -eps))
        torch.testing.assert_close(guided.match_size(x, x+.04, x+.02), x+.02)
        with self.assertRaises(ValueError):
            guided.box(x, z, radius=-1)

    def test_components_and_regional_controls(self):
        torch.manual_seed(9603)
        x, y = [torch.rand(2, 1, 25, 30, dtype=torch.double) for _ in range(2)]
        error = y-x
        torch.testing.assert_close(sum(ca.components(error)), error)
        torch.testing.assert_close(ca.rescale(x, y, (0., 0., 0.)), x)
        torch.testing.assert_close(ca.rescale(x, y), y)
        z = x+.02*error
        torch.testing.assert_close(ca.sharpen(x, z, 1.), z)
        self.assertTrue((ca.sharpen(x, z, 3.)-x).abs().max() <= 8/255+1e-10)
        a = regional.support(x)
        self.assertTrue(a.min() >= 0 and a.max() <= 1)
        torch.testing.assert_close(regional.combine(x, y, a*0), y)
        torch.testing.assert_close(regional.combine(x, y, a*0+1), x)
        torch.testing.assert_close(regional.combine(x, y, a, amount=0.), x)
        x = x.requires_grad_()
        def guarded(t):
            return regional.combine(t, y, regional.support(t), amount=.3)
        self.assertTrue(torch.autograd.gradcheck(guarded, (x,), fast_mode=True))

    def test_agreement_calibration_reuses_the_reference(self):
        torch.manual_seed(814)
        net = self.model.classifier
        net.backbone.conv1 = nn.Conv2d(1, 2, 1).double()
        net.forward = lambda t: net.backbone.fc(net.backbone.avgpool(net.backbone.conv1(t)).flatten(1))
        x = (.2+.6*torch.rand(2, 1, 20, 20, dtype=torch.double)).requires_grad_()
        field = torch.randn_like(x)*.1
        spatial = local.SpatialReadout("all", width=4).double()
        model = ca.CalibratedRestore(self.model, spatial, bands=(1., 1.5, 1.5), protect=True)
        out = model(x, field)
        self.assertEqual(self.noise.calls, [179, 179, 15, 47])
        self.assertTrue((out-x).abs().max() <= 8/255+1e-10)
        self.assertTrue(torch.autograd.gradcheck(lambda v: model(v, field), (x,), fast_mode=True))
        with torch.no_grad():
            torch.testing.assert_close(out, model(x, field))
            u, v = cues.early(self.model, x, field)
            torch.testing.assert_close(ca.iterate(net, x, x, v, rule="constant", bound=False),
                                       guided.corrected(net, x, x, v, steps=6))

    def test_pixel_interventions_separate_over_and_undershoot(self):
        x = torch.tensor([.25, .6, .3, .7, .4]).view(1, 1, 1, 5)
        z = torch.tensor([.3, .1, .2, .8, .7]).view_as(x)
        clean = torch.tensor([.4, .4, .4, .6, .4]).view_as(x)
        good, rest = interventions.split(x, z, clean)
        torch.testing.assert_close(good.flatten(), torch.tensor([.05, -.2, 0., 0., 0.]))
        torch.testing.assert_close(x+good+rest, z)
        self.assertTrue(((x+good-clean).abs() <= (x-clean).abs()).all())
        outputs, info = interventions.diagnostics(x, z, clean, torch.ones_like(x).bool())
        torch.testing.assert_close(outputs["inside"], z)
        torch.testing.assert_close(outputs["outside"], x)
        torch.testing.assert_close(info["overshot_fraction"], torch.tensor([.2]))
        with self.assertRaises(ValueError):
            interventions.diagnostics(x, z, x, torch.ones_like(x).bool())

    def test_bounded_bias_frequency_gain(self):
        torch.manual_seed(2601)
        x = (.2+.6*torch.rand(2, 1, 21, 21, dtype=torch.double)).requires_grad_()
        z = x+.007*torch.sin(x*5)
        torch.testing.assert_close(bias.expand(x, z, gain=1), z)
        torch.testing.assert_close(bias.expand(x, z, gain=2, dc=2, detail=2), 2*z-x)
        for mode in ("linear", "temperature"):
            def f(a):
                return bias.expand(a, z.detach(), size=5, gain=3., dc=3., detail=2., protect=1., mode=mode)
            self.assertTrue(torch.autograd.gradcheck(f, (x,), fast_mode=True))
            self.assertLess(float((f(x)-x).detach().abs().max()), 8/255+1e-8)
        with self.assertRaises(ValueError):
            bias.expand(x, z, size=6)

    def test_diagnostic_permutations_keep_population_and_exclude_self(self):
        y = torch.tensor([1, 1, 0, 0, 2, 1, 2, 0, 2, 2])
        for mode in ("within", "between", "random"):
            ix = replacement.permutation(y, mode)
            self.assertEqual(len(ix.unique()), len(y))
            self.assertFalse((ix == torch.arange(len(y))).any())
            if mode != "random":
                self.assertTrue(torch.all((y == y[ix]) == (mode == "within")))
        v = torch.arange(20).reshape(10, 2).double()
        mean = replacement.matched_class_mean(v, y)
        for j in range(len(y)):
            torch.testing.assert_close(mean[j], v[(y == y[j]) & (torch.arange(len(y)) != j)].mean(0))
        with self.assertRaises(ValueError):
            replacement.permutation(torch.tensor([0, 0, 1]), "between")
