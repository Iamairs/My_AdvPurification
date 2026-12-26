import unittest

import torch

from advpur.common.models.diffusion import build_diffusion
from advpur.research.diffpure.shared_restore import trajectory as flow
from advpur.research.diffpure.shared_restore.joint import JointDenoiser


class TestPairedPath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(267)
        raw, process = build_diffusion(dict(
            image_size=16, in_channels=1, model_channels=32, attention_resolutions=[8],
            channel_mult=[1, 2], num_res_blocks=1, learn_sigma=True, diffusion_steps=1000,
            noise_schedule="linear", use_scale_shift_norm=True, resblock_updown=False))
        with torch.no_grad():
            for p in raw.parameters():
                if p.ndim > 1 and p.abs().max().item() == 0:
                    p.normal_(0, .011)
        self.model = JointDenoiser(raw, process, torch.zeros(8), torch.tensor(.7)).eval()
        self.x = torch.rand(4, 1, 16, 16)
        self.clean = (self.x+.02*torch.randn_like(self.x)).clamp(0, 1)
        self.t = torch.tensor(flow.LEVELS)
        self.scales = flow.schedule(self.model)
        self.weights = torch.tensor([self.scales.get(i, 0.) for i in range(17)])

    def test_schedule_telescopes_and_perfect_predictions_reach_the_target(self):
        for count in (1, 2, 4):
            path = flow.increments(self.scales, count)
            self.assertAlmostEqual(sum(delta for _, delta in path), 1)
            state = self.x
            for t, delta in path:
                expected = self.scales[t]*self.x+(1-self.scales[t])*self.clean
                torch.testing.assert_close(state, expected)
                self.assertGreater(delta, 0)
                state = (state+delta*(self.clean-self.x)).clamp(0, 1)
            torch.testing.assert_close(state, self.clean)
        with self.assertRaises(ValueError):
            flow.PairedPath(self.model, steps=3)
        with self.assertRaises(ValueError):
            flow.PairedPath(self.model, steps=1, source="other")

    def test_one_step_is_the_original_self_condition(self):
        ref, low = self.model.estimate(self.x, source="self")
        for source in ("update", "fixed"):
            path = flow.PairedPath(self.model, steps=1, source=source)
            z, v = path.states(self.x)[0]
            torch.testing.assert_close(z, ref, rtol=0, atol=0)
            torch.testing.assert_close(v, low, rtol=0, atol=0)
        t = torch.full((len(self.x),), 16)
        proposal, feature, mass = flow.fit_points(self.model, "bridge", self.weights, self.x, self.clean, t)[0]
        self.assertEqual(mass, 1)
        torch.testing.assert_close(proposal, ref, rtol=0, atol=0)
        torch.testing.assert_close(low, feature, rtol=0, atol=0)

    def test_no_clean_target_in_actual_rollout_and_no_shortcut(self):
        results = []
        for c in (self.clean, self.x*0):
            endpoints = flow.fit_points(self.model, "rollout", self.weights, self.x, c, self.t)
            self.assertEqual([v[-1] for v in endpoints], [.25, .75])
            results.append(endpoints[-1][0])
        torch.testing.assert_close(*results, atol=0, rtol=0)
        expected = flow.PairedPath(self.model, steps=2)(self.x)
        torch.testing.assert_close(results[0], expected, atol=2e-7, rtol=0)
        with self.assertRaises(ValueError):
            flow.fit_points(self.model, "guess", self.weights, self.x, self.clean, self.t)

    def test_shared_total_budget_gradients_and_reference_policy(self):
        x = self.x.requires_grad_()
        for source in ("fixed", "update", "none"):
            references = []
            handle = self.model.condition.register_forward_hook(lambda _, args, out: references.append(args[0]))
            try:
                path = flow.PairedPath(self.model, steps=4, source=source)
                states = path.states(x)
                for z, _ in states:
                    self.assertTrue(torch.all((0 <= z) & (z <= 1)))
                    self.assertLess(float((z-x).abs().max().detach()), 8/255+2e-6)
                last = states[-1][0]
                grad = torch.autograd.grad(last.sum(), x)[0]
                self.assertTrue(torch.isfinite(grad).all() and (grad-1).abs().max() > 0)
                self.assertEqual(len(references), 0 if source == "none" else 4)
                if references:
                    self.assertEqual(torch.equal(references[0], references[-1]), source == "fixed")
            finally:
                handle.remove()

    def test_single_channel_cannot_use_the_residual_output(self):
        layer = self.model.backbone.out[-1]
        for single in (True, False):
            path = flow.PairedPath(self.model, steps=2, single=single)
            z = path(self.x)
            grad = torch.autograd.grad(z.square().sum(), layer.weight)[0]
            self.assertGreater(float(grad[0].abs().sum()), 0)
            self.assertEqual(float(grad[1].abs().sum()) == 0, single)

    def test_fixed_time_preserves_weights_but_changes_the_observations(self):
        mixed, flat = [flow.PairedPath(self.model, steps=4, constant_time=k) for k in (False, True)]
        self.assertEqual([v for t, v in flat.sequence], [v for t, v in mixed.sequence])
        self.assertEqual([t for t, v in flat.sequence], [16]*4)
        self.assertEqual([t for t, v in mixed.sequence], [16, 12, 8, 4])
        self.assertFalse(torch.equal(mixed(self.x), flat(self.x)))

    def test_scoring_all_state_schedules_matches_direct_inference(self):
        import importlib
        from pathlib import Path
        import sys
        original = list(sys.path)
        previous = set(sys.modules)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"scripts/research/diffpure/shared_restore"))
            run = importlib.import_module("trajectory_eval")
            with torch.no_grad():
                for mode in run.MODES:
                    options = run.methods(mode, True)
                    predictor = run.Predictor(self.model, options, "cpu")
                    images, outputs = predictor(self.x)
                    self.assertEqual(list(images), list(options))
                    self.assertTrue(set(run.methods(mode, False)).issubset(images))
                    initial = next(iter(outputs.values()))[0]
                    self.assertTrue(all(torch.equal(t[0], initial) for t in outputs.values()))
                    self.assertTrue(all((z-self.x).abs().max() < 8/255+2e-6 for z in images.values()))
            self.assertEqual(sum(len(run.methods(k, False)) for k in flow.MODES), 6)
            for i in range(1, 21):
                draws = run.train.levels(i)
                self.assertEqual(sorted(draws.tolist()), sorted(2*flow.LEVELS))
                self.assertTrue(torch.equal(draws, run.train.levels(i)))
        finally:
            sys.path[:] = original
            for key in set(sys.modules)-previous:
                file = getattr(sys.modules.get(key), "__file__", None)
                if file and "scripts/research/diffpure" in Path(file).as_posix():
                    sys.modules.pop(key, None)
