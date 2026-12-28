"""Synthetic tests for the linear-amplitude retraining and restart contracts."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from advpur.research.diffpure.mstar_linear import inference, native, readout, resources, training, validation
from advpur.research.diffpure.mstar_linear.resources import Chips, configuration, tensor_digest
from scripts.research.diffpure.mstar_linear import audit


class MiniProcess:
    num_timesteps = 1000
    alphas_cumprod = np.linspace(.9999, .0001, 1000)

    def q_sample(self, x, t, noise):
        a = torch.as_tensor(self.alphas_cumprod**.5, dtype=torch.float32)[t, None, None, None]
        b = torch.as_tensor((1-self.alphas_cumprod)**.5, dtype=torch.float32)[t, None, None, None]
        return a*x+b*noise


class MiniDenoiser(nn.Conv2d):
    def __init__(self):
        super().__init__(1, 2, 1)

    def forward(self, x, t):
        return super().forward(x)


def make_data():
    data = {}
    for split, n in (("train", 8), ("val", 2)):
        x = torch.rand(n, 1, 12, 12, generator=torch.Generator().manual_seed(n))*.9
        data[split] = Chips(x, torch.arange(n), [f"{split}/a/{i}.png" for i in range(n)], {"split": split})
    return data


class RetrainingTests(unittest.TestCase):
    def test_loader_rejects_unregistered_or_changed_weights(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            inference.load_trained("historical")
        with tempfile.TemporaryDirectory() as tmp, patch.object(inference, "RECORDS", Path(tmp)):
            source = Path(tmp)/"example.pt"
            source.write_bytes(b"wrong content")
            report = dict(version=resources.VERSION, manifest=resources.MANIFEST,
                          classifiers={"resnet18": resources.READER},
                          stages={"native": {"path": str(source), "sha256": "expected"}})
            resources.atomic_json(Path(tmp)/"training.json", report)
            with self.assertRaisesRegex(ValueError, "audited checkpoint"):
                inference.load_trained("native")

    def test_defaults_and_separate_smoke(self):
        full, small = configuration(), configuration(True)
        stages = training.stages(full)
        self.assertEqual({k: v["steps"] for k, v in stages.items()},
                         {"shared": 25000, "b0": 10000, "d1": 10000, "direct75_120": 4000, "direct75_20": 4000})
        self.assertAlmostEqual(stages["shared"]["ema"], .9999**8)
        self.assertEqual(full["training"]["max_steps"], 200000)
        self.assertEqual(small["profile"], "smoke")
        self.assertEqual(full["linear_retraining"]["validation"]["split"], "val")
        with self.assertRaisesRegex(ValueError, "formal"):
            native.smoke_source(full, {}, None)
        with self.assertRaisesRegex(ValueError, "completed"):
            native.select_native(full, {}, [])

    def test_paired_archive_rejects_mixing_and_budget_violations(self):
        rows = make_data()
        recipe = dict(attack={"epsilon": 8/255}, manifest=resources.MANIFEST)
        data = {k: dict(ids=d.ids.copy(), values=d.clean+.01, digest=tensor_digest([d.clean+.01]))
                for k, d in rows.items()}
        payload = dict(recipe=recipe, inputs=data)
        resources.check_pairs(rows, recipe, payload)
        for kind in ("version", "order", "bytes", "nan", "epsilon", "test"):
            with self.subTest(kind):
                bad = copy.deepcopy(payload)
                v = bad["inputs"]["val"]
                if kind == "version":
                    bad["recipe"]["manifest"] = "sqrt"
                if kind == "order":
                    v["ids"].reverse()
                if kind == "bytes":
                    v["values"].add_(.001)
                if kind == "nan":
                    v["values"].fill_(float("nan"))
                    v["digest"] = tensor_digest([v["values"]])
                if kind == "epsilon":
                    v["values"].add_(.04)
                    v["digest"] = tensor_digest([v["values"]])
                if kind == "test":
                    bad["inputs"]["test"] = v
                with self.assertRaises(ValueError):
                    resources.check_pairs(rows, recipe, bad)

    def test_order_and_two_rng_streams_can_be_replayed(self):
        cfg = configuration()
        ids = training.order(2334, 25000, 16, 42026)
        self.assertEqual(tensor_digest([ids]), "f375a6b8abf926bcee53cbddc5fc2d7a66444962ea0f5c638f350e7498c459ef")
        data = make_data()["train"]
        one = training.Draws("shared", training.stages(cfg)["shared"], data, MiniProcess(), torch.device("cpu"))
        one.inputs(1)
        state = one.state()
        expected = one.inputs(2)
        one.restore(state)
        for x, y in zip(expected, one.inputs(2), strict=True):
            self.assertTrue(torch.equal(x, y))
        with self.assertRaisesRegex(ValueError, "RNG"):
            one.restore({"gaussian": state["gaussian"]})

    def test_shared_training_restarts_exactly_after_interrupted_save(self):
        cfg = configuration(True)
        dev = torch.device("cpu")
        data = make_data()

        def interrupted(path, payload):
            resources.save_tensor(path, payload)
            raise InterruptedError("simulated restart")

        def build(*unused, **kwargs):
            return MiniDenoiser(), MiniProcess(), {"sha256": None}

        def run(folder):
            return training.train(cfg, data, None, dev, "shared", None, folder)

        with tempfile.TemporaryDirectory() as tmp, patch.object(training.diffusion, "load_diffusion", build):
            folder = Path(tmp)
            direct = torch.load(run(folder/"direct"), weights_only=True)
            with patch.object(training, "save_tensor", interrupted), self.assertRaises(InterruptedError):
                run(folder/"restart")
            result = run(folder/"restart")
            self.assertEqual(run(folder/"restart"), result)
            resumed = torch.load(result, weights_only=True)
            for key in ("ema_digest", "weights_digest", "stamp", "step"):
                self.assertEqual(resumed[key], direct[key])
            for key in ("gaussian", "time"):
                self.assertTrue(torch.equal(resumed["streams"][key], direct["streams"][key]))
            cfg["linear_retraining"]["shared"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "Different|different"):
                run(folder/"restart")

    def test_feature_regression_uses_train_only_stats_and_is_bound_to_unet(self):
        cfg = configuration(True)
        params = cfg["linear_retraining"]["readout"]
        x, y = torch.randn(8, 1024), torch.randn(8, 512)
        mlp, trace = readout.regress(x, y, params)
        self.assertEqual(trace[-1]["epoch"], 2)
        torch.testing.assert_close(mlp.mean, x.mean(0))
        torch.testing.assert_close(mlp.output_center, y.mean(0))
        raw = torch.cat((torch.zeros(8, 896), x), dim=1)
        self.assertEqual(mlp(raw).shape, y.shape)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            readout.regress(x, torch.zeros_like(y), params)
        with self.assertRaisesRegex(ValueError, "clean train"):
            readout.fit(cfg, None, None, make_data()["val"], None, None, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            identity = dict(diffusion="abc", settings=params)
            state = dict(identity=identity, reader=mlp.state_dict(), trace=trace)
            sha = resources.save_tensor(folder/"reader.pt", state)
            resources.atomic_json(folder/"reader.json", dict(identity=identity, trace=trace, sha256=sha))
            other = readout.load_readout(folder, identity, "cpu")
            self.assertTrue(torch.equal(mlp(raw), other(raw)))
            with self.assertRaisesRegex(ValueError, "do not match"):
                readout.load_readout(folder, {**identity, "diffusion": "stale"}, "cpu")

    def test_recovery_and_loss_are_per_image_and_distinct(self):
        labels = torch.tensor([0, 1, 2, 3])
        raw, result = torch.tensor([0, 2, 2, 0]), torch.tensor([1, 1, 2, 3])
        self.assertEqual(validation.compare(result, raw, labels),
                         {"input_correct": 2, "correct": 3, "recovered": 2, "lost": 1})
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            validation.compare(result[:2], raw, labels)
        x = {"resnet18": raw}
        y = {"resnet18": result, "rmse": torch.tensor([1., 2., 3., 4.])}
        summary = validation.summarize({"reference": {"clean": x, "pgd10": y}},
                                       {"clean": x, "pgd10": x}, labels)
        self.assertEqual(summary["reference"]["both_correct"], {"resnet18": 1})
        self.assertEqual(summary["reference"]["pgd10"]["rmse"], 2.5)

    def test_audit_recounts_from_aligned_predictions(self):
        chips = make_data()["val"]
        raw = {"clean": {"resnet18": [0, 1]}, "pgd10": {"resnet18": [1, 1]}}
        record = {"ids": chips.ids, "labels": chips.labels.tolist(), "results": {"reference": raw}}
        exact = {"correct": 2, "input_correct": 2, "recovered": 0, "lost": 0}
        expected = {"reference": {"clean": {"resnet18": exact}, "both_correct": {"resnet18": 1},
                                  "pgd10": {"resnet18": {**exact, "correct": 1, "input_correct": 1}}}}
        audit.check_records(record, chips, raw, expected)
        with self.assertRaisesRegex(ValueError, "Samples"):
            audit.check_records({**record, "ids": chips.ids[::-1]}, chips, raw, expected)
        expected["reference"]["both_correct"]["resnet18"] = 2
        with self.assertRaisesRegex(ValueError, "intersection"):
            audit.check_records(record, chips, raw, expected)
        expected["reference"]["pgd10"]["resnet18"]["recovered"] = 1
        with self.assertRaisesRegex(ValueError, "counts"):
            audit.check_records(record, chips, raw, expected)

    def test_full_ddim_starting_times_and_input_gradients(self):
        class Purifier(nn.Module):
            def __init__(self, level):
                super().__init__()
                self.steps, self.noise_steps, self.sampler = 20, level, "ddim"
                self.process, self.sampling = MiniProcess(), {"ddim_eta": 0}

            def _reverse(self, value):
                return value

        for level in (180, 120, 20):
            model = readout.LinearRestore(Purifier(level), None, None)
            x = torch.full((2, 1, 8, 8), .51, requires_grad=True)
            y = model.generate(x, torch.zeros_like(x))
            expected = float(MiniProcess.alphas_cumprod[level-1]**.5)
            grad = torch.autograd.grad(y.sum(), x)[0]
            torch.testing.assert_close(grad, torch.full_like(x, expected))
            model.purifier.steps = 1
            with self.assertRaisesRegex(ValueError, "DDIM"):
                model.generate(x, torch.zeros_like(x))
