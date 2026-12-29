"""Matched and transfer PGD samples must stay paired across readers and guides."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from advpur.research.diffpure.mstar_linear import cross_read as cr, inference, readout, resources, sampled
from scripts.research.diffpure.mstar_linear import describe_vgg_vit as report


class CrossReadTests(unittest.TestCase):
    def test_cache_fetch_binds_source_and_checks_pixels_labels_and_paths(self):
        x = np.zeros((2, 1, 2, 2), np.float32)
        scores = dict(labels=np.array([2, 2]), sample_ids=np.arange(2), adv_predictions=np.array([1, 0]))
        chips = resources.Chips(torch.from_numpy(x), torch.tensor([2, 2]), ["first", "second"], {})
        meta = dict(attack={"name": "pgd"}, adv_sha256="raw", scores_sha256="scores")
        group = SimpleNamespace(metadata=meta)

        def select(key, sha):
            self.assertEqual((key, sha), ("vgg19/pgd_8_255", "classifier"))
            return group

        archive = SimpleNamespace(group=select, ids=chips.ids)
        def load(clean, **changes):
            group.fetch = lambda ids: (clean, x+.01, {**scores, **changes})
            return sampled.fetch(archive, chips, "vgg19", "classifier", sampled.PGD)

        values, pred, record = load(x)
        self.assertEqual(pred.tolist(), [1, 0])
        self.assertEqual(record["sha256"], "raw")
        torch.testing.assert_close(values, chips.clean+.01)
        for clean, changes in [(x+.001, {}), (x, dict(labels=np.array([0, 2]))),
                               (x, dict(sample_ids=np.array([1, 0])))]:
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                load(clean, **changes)

    def test_views_share_one_pair_of_observations_and_one_base_image(self):
        class Model(readout.LinearRestore):
            def observe(self, x, z):
                first.append(x+z)
                return first[-1], (x+z).flatten(1)

            def generate(self, x, z):
                generated.append(x*.9)
                return generated[-1]

            def correct(self, base, target):
                corrected.append((base, target))
                return base+.002

        first, generated, corrected, predicted = [], [], [], []
        def predict(x):
            predicted.append(x)
            return x.flatten(1)

        classifier = nn.Module()
        classifier.backbone = nn.Module()
        classifier.backbone.fc = nn.Identity()
        model = Model(None, classifier, None)
        guides = {key: SimpleNamespace(classifier=None, predict=predict, correct=model.correct)
                  for key in inference.EXTRA_READERS}
        x, z = torch.full((2, 1, 2, 5), .4), torch.full((2, 1, 2, 5), .1)
        with patch.object(cr.specialist, "logits", lambda k, net, values: values):
            images, refs = cr.views(model, guides, x, z, 123)
        self.assertEqual((len(generated), len(first), len(corrected), len(predicted)), (1, 2, 3, 4))
        self.assertEqual(set(images), {"unguided", *cr.GUIDES})
        self.assertEqual(set(refs), set(cr.GUIDES))
        for i, seen in enumerate(predicted):
            self.assertIs(seen, first[i % 2])
        for base, target in corrected:
            self.assertIs(base, images["unguided"])
            torch.testing.assert_close(target, x.flatten(1))

    def test_sde_and_raw_scores_do_not_use_the_reference_branch(self):
        x = torch.rand(5, 1, 16, 16)
        chips = resources.Chips(x, torch.arange(5), list("abcde"), {})
        fields = torch.zeros_like(x)
        calls = []
        def sde(value, noise, brownian_entropy):
            calls.append(brownian_entropy)
            return value*.95+noise

        class Reader(nn.Module):
            def forward(self, value):
                return value.flatten(1)[:, :10]

        for model, tag in ((None, "input"), (sde, "final")):
            result = cr.score(model, {}, {"vgg19": Reader()}, chips, x, fields, dict(batch=2, seed=21), "cpu")
            self.assertEqual(set(result), {tag})
            self.assertEqual(result[tag]["vgg19"], Reader()(x).argmax(1).tolist())
        self.assertEqual(calls, [21, 23, 25])

    def test_report_distinguishes_attack_source_guide_and_image_reader(self):
        def image(vgg, vit):
            values = {key: [0]*4 for key in cr.READERS}
            values.update(vgg19=vgg, vit_tiny_patch16=vit)
            return {**values, **{k: [1.]*4 for k in report.METRICS}}

        yes, no = [0]*4, [1]*4
        source = "vgg19"
        results = dict(unguided=image([0, 0, 1, 1], no), resnet18=image([1, 0, 0, 1], no),
                       vgg19=image([1, 0, 0, 0], [1, 1, 1, 0]), vit_tiny_patch16=image(no, yes),
                       reference=dict(resnet18=no, vgg19=[1, 0, 0, 1], vit_tiny_patch16=yes))
        data = dict(input={source: {"input": image(no, yes)}}, direct75_120={source: results})
        images, guides = report.recount(data, np.zeros(4, dtype=int))
        self.assertEqual((len(images), len(guides)), (5, 2))
        row = next(r for r in images if r["image"] == "vgg19")
        self.assertEqual([row["vgg19_gained"], row["vit_tiny_patch16_lost"], row["vgg_vit_both_correct"]], [3, 3, 1])
        self.assertEqual(guides[0]["classifier"], source)
        self.assertEqual(guides[1]["pgd_source"], source)
        self.assertEqual(guides[0]["gained_vs_unguided"], 2)
        self.assertEqual(guides[0]["lost_with_wrong_reference"], 1)
        self.assertEqual(guides[0]["reference_agreement"], 3)
        self.assertEqual(guides[1]["matched"], 4)
        results["reference"]["vgg19"] = [0]*3
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report.recount(data, np.zeros(4, dtype=int))
        results["reference"]["vgg19"] = [0, 0, 0, 10]
        with self.assertRaisesRegex(ValueError, "decision"):
            report.recount(data, np.zeros(4, dtype=int))

    def test_method_comparison_counts_both_directions_and_keeps_sources_distinct(self):
        data = {}
        for name in cr.MODELS[1:]:
            stages = ("unguided", *cr.GUIDES) if name in inference.SPECIALISTS else ("final",)
            hit = [0, 1, 1, 0, 0] if name == "d1" else [1, 1, 0, 0, 1]
            data[name] = {s: {tag: {key: hit for key in inference.EXTRA_READERS} for tag in stages} for s in cr.SOURCES}
        rows = report.paired(data, np.zeros(5, dtype=int))
        self.assertEqual(len(rows), 48)
        self.assertTrue(all(r["pgd_source"] in ("clean", "resnet18", r["classifier"]) for r in rows))
        for row in rows:
            if row["second"] == "d1":
                self.assertEqual([row[k] for k in ("first_only", "second_only", "both", "neither")], [1, 2, 1, 1])
