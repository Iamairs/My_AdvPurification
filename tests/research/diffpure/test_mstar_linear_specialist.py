"""Frozen-classifier matched readouts and paired controls on synthetic fixtures."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.models.classifier import ImageClassifier
from advpur.research.diffpure.mstar_linear import comparison, inference, readout, resources, sampled, specialist
from scripts.research.diffpure.mstar_linear import check_chain, check_precision, describe


class SpecialistTests(unittest.TestCase):
    def test_direct75_specialists_cannot_use_a_different_unet_or_the_shared_record(self):
        paths = {name: inference.specialist_record(name) for name in inference.SPECIALISTS}
        self.assertEqual(len(set(paths.values())), 3)
        self.assertEqual(paths["shared"].name, "specialists.json")
        with self.assertRaisesRegex(ValueError, "DDIM"):
            inference.load_specialist("vgg19", name="b0")
        with self.assertRaisesRegex(ValueError, "No mobilenet"):
            inference.load_specialist("mobilenet_v1", name="direct75_20")
        with tempfile.TemporaryDirectory() as tmp:
            train = dict(split="train", count=2334, manifest_sha256=resources.MANIFEST)
            cfg = resources.configuration()
            for key in inference.EXTRA_READERS:
                bindings = []
                for name in paths:
                    path = Path(tmp)/name
                    path.write_text(name, encoding="utf-8")
                    bindings.append(specialist.identity(cfg, key, train, path))
                self.assertEqual(len({item["classifier"] for item in bindings}), 1)
                self.assertEqual(len({item["diffusion"] for item in bindings}), 3)

    def test_detection_batch_slots_keep_shape_order_and_only_the_selected_images(self):
        positions = [16, 32, 68, 3, 35, 66, 64, 0]
        batches = check_precision.assigned_batches(positions, 69)
        seen = []
        for n, pairs in batches:
            for slot, i in pairs.items():
                seen.append(i)
                self.assertEqual(positions[i] % 32, slot)
                self.assertEqual(n, 5 if positions[i] >= 64 else 32)
        self.assertEqual(sorted(seen), list(range(len(positions))))
        values = torch.rand(len(positions), 1, 2, 5)
        scores = check_precision.replay(torch.nn.Flatten(), values, "default", "cpu", batches=batches)
        self.assertTrue(torch.equal(values.flatten(1), scores))
        with self.assertRaisesRegex(ValueError, "Invalid archive position"):
            check_precision.assigned_batches([69], 69)

    def test_vgg_native_pool_is_identical_in_values_and_backward(self):
        original = torch.nn.AdaptiveAvgPool2d((4, 4))
        adapter = inference._NativeVGGPool()
        x = torch.randn(2, 512, 4, 4, requires_grad=True)
        v = torch.randn_like(x)
        self.assertTrue(torch.equal(adapter(x), original(x)))
        self.assertTrue(torch.equal(torch.autograd.grad(adapter(x), x, v)[0],
                                    torch.autograd.grad(original(x), x, v)[0]))
        with self.assertRaisesRegex(ValueError, "native 4x4"):
            adapter(x[:, :, :3])

    def test_chain_smoke_rejects_changed_inference_or_zero_gradients(self):
        class Probe(torch.nn.Module):
            gradient_mode = "direct"

            def forward(self, x, *, noise, brownian_entropy):
                return .8*x+noise*.01

        x = torch.full((1, 1, 4, 4), .4)
        reader = torch.nn.Flatten()
        field = torch.ones_like(x)
        report = check_chain.check(Probe(), reader, x, field)
        self.assertEqual(report["max_diff_vs_scoring"], 0.)
        self.assertAlmostEqual(report["input_gradient_norm"], .8)
        class Zero(torch.nn.Module):
            def forward(self, y):
                return 0*reader(y)

        with self.assertRaisesRegex(ValueError, "Invalid gradient"):
            check_chain.check(Probe(), Zero(), x, field)

        class Inconsistent(Probe):
            def forward(self, x, **kwargs):
                return x*(.8 if torch.is_grad_enabled() else .9)

        with self.assertRaises(AssertionError):
            check_chain.check(Inconsistent(), reader, x, field)

    def test_feature_interface_matches_frozen_logits_and_input_gradient(self):
        for key in specialist.DIMS:
            with self.subTest(key=key):
                torch.manual_seed(77)
                spec = specialist.classifier_settings(key)
                net = ImageClassifier(spec, 10, .15, .12).eval().requires_grad_(False)
                x = torch.rand(1, 1, 128, 128, requires_grad=True)
                stats, target = specialist.features(key, net, x)
                self.assertEqual((stats.size(1), target.size(1)), specialist.DIMS[key])
                with sdpa_kernel(SDPBackend.MATH):
                    scores = net(x)
                computed = specialist.logits(key, net, target)
                self.assertTrue(torch.equal(computed, scores))
                a, b = [torch.autograd.grad(z.sum(), x)[0] for z in (computed, scores)]
                self.assertTrue(torch.equal(a, b))
                self.assertGreater(a.norm().item(), 0.)
                net.train()
                with self.assertRaisesRegex(ValueError, "training mode"):
                    specialist.features(key, net, x)

    def test_specialist_binding_rejects_non_train_data_and_wrong_classifier(self):
        cfg = resources.configuration()
        train = dict(split="train", count=2334, manifest_sha256=resources.MANIFEST)
        for override in (dict(split="test"), dict(count=8), dict(manifest_sha256="sqrt")):
            with self.assertRaisesRegex(ValueError, "training split"):
                specialist.identity(cfg, "mobilenet_v1", {**train, **override}, None)
        with self.assertRaisesRegex(ValueError, "load_trained"):
            inference.load_specialist("resnet18")
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/"checkpoint.pt"
            checkpoint.write_bytes(b"synthetic shared fixture")
            identities = [specialist.identity(cfg, name, train, checkpoint) for name in specialist.DIMS]
            self.assertEqual(len({identity["classifier"] for identity in identities}), 3)
            self.assertEqual(len({identity["diffusion"] for identity in identities}), 1)
            self.assertNotIn(resources.READER, [identity["classifier"] for identity in identities])

    def test_descriptor_regression_reload_for_arbitrary_width(self):
        params = resources.configuration(True)["linear_retraining"]["readout"]
        x, y = torch.randn(8, 24), torch.randn(8, 13)
        net, trace = readout.regress(x, y, params, descriptor_dims=(24, 13))
        self.assertEqual(net(x).shape, (8, 13))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            identity = dict(descriptor_dims=[24, 13], settings=params, classifier="a")
            payload = dict(identity=identity, trace=trace, reader=net.state_dict())
            digest = resources.save_tensor(folder/"reader.pt", payload)
            resources.atomic_json(folder/"reader.json", dict(identity=identity, trace=trace, sha256=digest))
            reloaded = readout.load_readout(folder, identity, "cpu")
            self.assertTrue(torch.equal(reloaded(x), net(x)))
            with self.assertRaisesRegex(ValueError, "do not match"):
                readout.load_readout(folder, {**identity, "classifier": "b"}, "cpu")

    def test_feature_correction_preserves_outer_derivatives_and_pixel_bound(self):
        model = specialist.SpecialistRestore(None, None, None, "mobilenet_v1")
        x = torch.rand(2, 1, 4, 4, requires_grad=True)
        target = torch.rand(2, 16, requires_grad=True)
        with patch.object(specialist, "features", lambda key, net, z: (None, z.flatten(1))):
            y = model.correct(x, target)
            grads = torch.autograd.grad(y.sum(), (x, target))
            self.assertTrue(all(g.isfinite().all() and g.norm() > 0 for g in grads))
            with torch.no_grad():
                inference_y = model.correct(x.detach(), target.detach())
            self.assertTrue(torch.equal(y, inference_y))
            self.assertGreater((y-x).abs().max().item(), 0)
            self.assertLessEqual((y-x).abs().max().item(), 6/255+1e-6)

    def test_paired_guides_compare_same_original_and_unguided_images(self):
        key = "mobilenet_v1"
        labels = torch.tensor([0, 0, 0, 0])
        decisions = dict(input=[0, 0, 1, 1], unguided=[0, 1, 1, 1], resnet_guided=[0, 1, 0, 1],
                         reference=[0, 1, 0, 0], matched=[1, 0, 0, 0], matched_by_resnet=[1, 1, 0, 0])
        items = dict(**decisions, **{k: [1.]*4 for k in comparison.METRICS})
        raw = {route: {key: items["input"], "resnet18": [0, 1, 1, 1]} for route in comparison.ROUTES}
        final = {route: {key: items["resnet_guided"], "resnet18": [0, 0, 0, 1]} for route in comparison.ROUTES}
        base = {route: {key: items["unguided"], "resnet18": [0, 0, 1, 1]} for route in comparison.ROUTES}
        reference = {route: {"resnet18": [0, 1, 0, 0]} for route in comparison.ROUTES}
        shared = dict(final=final, unguided=base, reference=reference)
        views = {route: items for route in comparison.ROUTES}
        rows = comparison.paired_rows({key: views}, labels, raw, shared)
        self.assertEqual([row["input"] for row in rows], ["clean", sampled.PGD])
        self.assertEqual(rows[1]["gain_vs_resnet_guided"], 2)
        self.assertEqual(rows[1]["loss_vs_resnet_guided"], 1)
        self.assertEqual(rows[1]["both_matched"], 2)
        transitions = describe.guide_transitions({key: views}, raw, shared, labels.numpy(), ["class0"])
        self.assertEqual(len(transitions), 8)
        self.assertEqual(transitions[-1]["same_label_count"], 2)
        self.assertEqual(transitions[-1]["recovered_with_correct_ref_count"], 2)
        self.assertEqual(transitions[-1]["base_right_ref_wrong_count"], 0)
        self.assertEqual(transitions[1]["base_right_ref_wrong_count"], 1)
        with self.assertRaisesRegex(ValueError, "routes"):
            comparison.paired_rows({key: dict(**views, cw=items)}, labels, raw, shared)
        raw["clean"][key] = [1]*4
        with self.assertRaisesRegex(ValueError, "different inputs"):
            comparison.paired_rows({key: views}, labels, raw, shared)
