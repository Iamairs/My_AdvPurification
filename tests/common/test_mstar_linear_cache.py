import unittest
from types import SimpleNamespace

import numpy as np
import torch

from advpur.common.config import load_config
from advpur.common.evaluation.mstar_linear_cache import LinearArchive, LinearGroup, LinearTransferInputs


class LinearArchiveTests(unittest.TestCase):
    def setUp(self):
        self.keys = ["test/a/0.png", "test/a/1.png", "test/b/2.png"]
        clean = np.array([.1, .2, .3], np.float32).reshape(3, 1, 1, 1)
        self.cache = LinearArchive.__new__(LinearArchive)
        self.cache.ids, self.cache.clean = self.keys, clean
        self.cache.evaluation = np.array([2, 0])
        self.cache.root = "fixture"
        self.data = SimpleNamespace(records=[dict(output=sid, png_sha256=str(i)) for i, sid in enumerate(self.keys)])
        meta = dict(attack=dict(name="cw", norm="L2", steps=1000), adv_sha256="sha")
        values = clean[[2, 0]] + .01
        scores = dict(labels=np.array([1, 0]), sample_ids=np.array([2, 0]), l2=np.array([.01, .01]),
                      linf=np.array([.01, .01]))
        self.group = LinearGroup(self.cache, meta, values, scores)

    def test_l2_gathers_by_id_and_handles_different_order(self):
        cohort = self.cache.subset(self.data)
        self.assertEqual([r["output"] for r in cohort.records], self.keys[::2])
        self.assertEqual(len(self.data.records), 3)
        images = torch.from_numpy(self.cache.clean[[0, 2]])
        labels = torch.tensor([0, 1])
        actual = self.group.batch(images, labels, self.keys[::2])
        torch.testing.assert_close(actual, images+.01, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "clean batch"):
            self.group.batch(images+.01, labels, self.keys[::2])
        with self.assertRaisesRegex(ValueError, "clean batch"):
            self.group.batch(images, labels.flip(0), self.keys[::2])
        with self.assertRaises(KeyError):
            self.group.fetch(self.keys)

    def test_test_only_and_source_binding(self):
        for split in ("train", "val"):
            with self.assertRaisesRegex(ValueError, "test split"):
                LinearArchive(None, SimpleNamespace(split=split))
        self.cache.groups = {"resnet18/cw": {"checkpoint_sha256": "required"}}
        with self.assertRaisesRegex(ValueError, "source classifier"):
            self.cache.group("resnet18/cw", "other")

    def test_refuse_mixed_protocols_and_silent_subsets(self):
        self.cache.group = lambda *args: self.group
        cases = [dict(name="cw", cache_group="resnet18/cw", target="classifier", norm="l2", algorithm="cw")]
        with self.assertRaisesRegex(ValueError, "1925"):
            LinearTransferInputs(self.cache, self.data, cases, {"sha256": "sha"})
        for extra in ({"target": "defence"}, {"epsilon": 8/255}, {"steps": 20}, {"norm": "linf"}):
            with self.assertRaisesRegex(ValueError, "Configured attack"):
                LinearTransferInputs(self.cache, self.data, [{**cases[0], **extra}], {"sha256": "sha"})

    def test_rejects_corrupt_arrays_and_wrong_linf_budget(self):
        self.group.metadata["attack"] = dict(norm="Linf", epsilon=.005)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.group.fetch(self.keys[::2])
        self.group.images[0] = np.nan
        with self.assertRaisesRegex(ValueError, "pixels"):
            self.group.fetch(self.keys[::2])

    def test_all_four_source_overlays_resolve_to_their_own_directories(self):
        for source in ("resnet18", "vgg19", "mobilenet_v1", "vit_tiny_patch16"):
            for suffix in ("", "_l2"):
                cfg = load_config(f"configs/experiments/shared/mstar_linear_cached{suffix}.yaml",
                                  overlays=[f"configs/classifiers/mstar_linear_{source}.yaml"])
                self.assertFalse(cfg["evaluation"]["save_adversarial_tensors"])
                self.assertTrue(cfg["evaluation"]["linear_mstar_attack_run"])
                self.assertEqual(cfg["evaluation"]["linear_evaluation_ids"], bool(suffix))
                self.assertTrue(all(c["cache_group"].startswith(source+"/") for c in cfg["attacks"]))
