"""Synthetic tests for the linear-amplitude retraining and restart contracts."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from advpur.research.diffpure.mstar_linear import inference, native, readout, resources, sampled, training, validation
from advpur.research.diffpure.mstar_linear.resources import Chips, configuration, tensor_digest
from scripts.research.diffpure.mstar_linear import audit, describe, retrain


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
        self.assertEqual(summary["reference"]["pgd10"]["resnet18"]["both_correct"], 1)
        self.assertEqual(summary["reference"]["pgd10"]["rmse"], 2.5)

    def test_audit_recounts_from_aligned_predictions(self):
        chips = make_data()["val"]
        raw = {"clean": {"resnet18": [0, 1]}, "pgd10": {"resnet18": [1, 1]}}
        record = {"ids": chips.ids, "labels": chips.labels.tolist(), "results": {"reference": raw}}
        exact = {"correct": 2, "input_correct": 2, "recovered": 0, "lost": 0, "both_correct": 2}
        expected = {"reference": {"clean": {"resnet18": exact},
                                  "pgd10": {"resnet18": {**exact, "correct": 1, "input_correct": 1, "both_correct": 1}}}}
        audit.check_records(record, chips, raw, expected, raw)
        with self.assertRaisesRegex(ValueError, "Samples"):
            audit.check_records({**record, "ids": chips.ids[::-1]}, chips, raw, expected, raw)
        with self.assertRaisesRegex(ValueError, "Incomplete routes"):
            audit.check_records(record, chips, raw, expected, (*raw, "cw"))
        expected["reference"]["pgd10"]["resnet18"]["both_correct"] = 2
        with self.assertRaisesRegex(ValueError, "intersection"):
            audit.check_records(record, chips, raw, expected, raw)
        expected["reference"]["pgd10"]["resnet18"]["both_correct"] = 1
        expected["reference"]["pgd10"]["resnet18"]["recovered"] = 1
        with self.assertRaisesRegex(ValueError, "counts"):
            audit.check_records(record, chips, raw, expected, raw)

    def test_sample_is_balanced_deterministic_and_excludes_calibration(self):
        archive = SimpleNamespace(evaluation=list(range(10, 250)), labels=np.arange(250) % 10,
                                  ids=[f"test/{i}.png" for i in range(250)])
        ids = sampled.select_ids(archive)
        self.assertEqual(len(set(ids)), 200)
        self.assertTrue(set(ids).isdisjoint(archive.ids[:10]))
        self.assertEqual([archive.ids.index(sid) % 10 for sid in ids], list(range(10))*20)
        archive.evaluation.reverse()
        self.assertEqual(sampled.select_ids(archive), ids)
        for invalid in (list(range(199)), [0]+list(range(240))):
            archive.evaluation = invalid
            with self.assertRaisesRegex(ValueError, "distinct"):
                sampled.select_ids(archive)

    def test_sample_limits_secondary_models_and_checks_input_digests(self):
        cfg = configuration()
        ids = [f"test/{i}.png" for i in range(200)]
        base = torch.arange(200, dtype=torch.float32).reshape(-1, 1, 1, 1)/210
        sources = {k: base+i/255 for i, k in enumerate(sampled.routes("input"))}
        fp = dict(split="test", sample_ids_sha256=resources.json_hash(ids),
                  tensors={k: tensor_digest([v]) for k, v in sources.items()})
        chips = Chips(base, torch.arange(10).repeat(20), ids, fp)
        for name in sampled.MODELS:
            plan, selected = validation.sources_for(cfg, chips, name, sources)
            self.assertEqual(plan["split"], "test")
            expected = ({"clean", "fgsm_8_255", "pgd_8_255", "autoattack_8_255", "cw", "deepfool"}
                        if name in ("input", "shared") else {"clean", "pgd_8_255"})
            self.assertEqual(set(selected), expected)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            sampled.routes("extra")
        with self.assertRaisesRegex(ValueError, "fixed test"):
            validation.sources_for(cfg, chips, "input", None)
        with self.assertRaisesRegex(ValueError, "reordered"):
            validation.sources_for(cfg, chips, "shared", {**sources, "cw": sources["cw"].flip(0)})
        with self.assertRaisesRegex(ValueError, "Smoke"):
            validation.sources_for(configuration(True), chips, "input", sources)

    def test_formal_training_fits_three_readouts_without_evaluation(self):
        cfg = configuration()
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(resources, "read_chips", return_value=make_data()),
              patch.object(native, "select_native", return_value=(Path("best.pt"), {"best": {}})),
              patch.object(resources, "frozen_reader", return_value=(None, {})),
              patch.object(resources, "pairs", return_value={}), patch.object(retrain, "release"),
              patch.object(training, "train", return_value=Path("last.pt")) as train,
              patch.object(validation, "assemble") as fit, patch.object(validation, "validate") as validate,
              patch.object(sampled, "inputs") as inputs):
            retrain.execute(cfg, torch.device("cpu"), Path(tmp), Path(tmp), ["example"])
            self.assertEqual(train.call_count, 5)
            self.assertEqual([call.args[3] for call in fit.call_args_list], ["shared", "direct75_120", "direct75_20"])
            self.assertTrue(all(call.kwargs["fit"] for call in fit.call_args_list))
            validate.assert_not_called()
            inputs.assert_not_called()

    def test_sample_pipeline_reuses_raw_predictions_and_counts_shared_views(self):
        class Reader(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.fc = nn.Identity()

            def forward(self, x):
                return x[:, 0, 0, :10]

        class Shared(readout.LinearRestore):
            def reference(self, x, noise):
                return self.classifier(x+noise)

            def generate(self, x, noise):
                return x*.9

            def correct(self, base, target):
                return base+.01

        cfg = configuration()
        ids = [f"test/{i}.png" for i in range(200)]
        base = torch.rand(200, 1, 12, 12, generator=torch.Generator().manual_seed(4))*.8
        sources = {k: base+i/255 for i, k in enumerate(sampled.routes("input"))}
        fp = dict(split="test", classes=list(range(10)), sample_ids_sha256=resources.json_hash(ids),
                  tensors={k: tensor_digest([v]) for k, v in sources.items()})
        chips = Chips(base, torch.arange(10).repeat(20), ids, fp)
        readers = {key: (Reader(), {"sha256": key}) for key in audit.READERS}
        model = Shared(SimpleNamespace(noise_steps=180), readers["resnet18"][0], None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/"last.pt"
            checkpoint.write_bytes(b"sample fixture")
            (root/"reader.pt").write_bytes(b"reader fixture")

            def run(name, purifier, source):
                return validation.validate(cfg, chips, purifier, readers, name, source, {"sha256": "train"},
                                           root/name, "cpu", sources=sources, arithmetic={"policy": "strict_fp32"})

            original = run("input", None, None)
            result = run("shared", model, checkpoint)
            self.assertEqual(result, run("shared", model, checkpoint))
            self.assertEqual(original["protocol"]["field"], result["protocol"]["field"])
            self.assertEqual(set(result["summary"]), {"reference", "unguided", "final"})
            raw = resources.read_json(root/"input/sample_metrics.json")["results"]["input"]
            record = resources.read_json(root/"shared/sample_metrics.json")
            audit.check_records(record, chips, raw, result["summary"], sampled.routes("shared"))
            self.assertEqual(result["summary"]["final"]["cw"]["resnet18"]["lost"], 0)
            self.assertGreater(result["summary"]["final"]["deepfool"]["change_rmse"], 0)
            (root/"shared/sample_metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                run("shared", model, checkpoint)

    def test_joint_recovery_requires_two_clean_hits_two_attack_misses_and_two_final_hits(self):
        labels = np.array([0, 0, 0, 0])
        raw = dict(clean=dict(resnet18=[0, 0, 0, 1], mobilenet_v1=[0, 0, 0, 0]),
                   cw=dict(resnet18=[1, 1, 1, 1], mobilenet_v1=[1, 1, 0, 1],
                           rmse=[1.]*4, ssim=[.4]*4, bright_iou=[.2]*4, edge_cos=[.7]*4))
        results = dict(final=dict(cw=dict(resnet18=[0, 0, 0, 0], mobilenet_v1=[0, 1, 0, 0],
                                          rmse=[.9]*4, ssim=[.5]*4, bright_iou=[.3]*4, edge_cos=[.8, .8, .6, .8])),
                       unguided=dict(cw=dict(resnet18=[1, 0, 0, 1], mobilenet_v1=[0, 0, 0, 0])),
                       reference=dict(cw=dict(resnet18=[0, 1, 1, 1])))
        row = describe.paired("shared", "cw", results, raw, labels)
        self.assertEqual([row[k] for k in ("clean_both", "joint_failure", "joint_recovery")], [3, 2, 1])
        self.assertEqual(row["improved_all"], 3)
        self.assertEqual(row["recovered_and_improved_all"], 1)
        self.assertEqual(row["resnet18_correction_gain"], 2)
        self.assertEqual(row["mobilenet_v1_correction_loss"], 1)
        self.assertEqual((row["reference_only"], row["final_only"]), (0, 3))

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
