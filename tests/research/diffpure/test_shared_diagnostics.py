import importlib
from pathlib import Path
import sys
import unittest

import numpy as np


class TestPairedDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = list(sys.path)
        cls.previous = set(sys.modules)
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"scripts/research/diffpure/shared_restore"))
        cls.transfer = importlib.import_module("diagnose_transfer")
        cls.identity = importlib.import_module("descriptor_identity")

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.saved
        for key in set(sys.modules)-cls.previous:
            file = getattr(sys.modules.get(key), "__file__", None)
            if file and "scripts/research/diffpure" in Path(file).as_posix():
                sys.modules.pop(key, None)

    def test_exact_self_match_versus_other_neighbors_and_chance(self):
        y = np.array([0, 0, 1, 1, 1])
        vec = np.eye(len(y))
        result = self.identity.identify(vec, vec, vec, y)
        self.assertTrue(np.all(result["rank"] == 1))
        self.assertTrue(np.all(result["peer"] != np.arange(5)))
        self.assertTrue(np.all(result["peer_layout"] == 0))
        self.assertEqual(self.identity.summarize(result)["random_expected"], 2.)
        tied = vec.copy()
        tied[1] = tied[0]
        self.assertEqual(self.identity.identify(tied, tied, vec, y)["rank"].tolist(), [2, 2, 1, 1, 1])
        with self.assertRaises(ValueError):
            self.identity.identify(vec, vec, vec, np.arange(5))

    def test_paired_fails_both_requires_clean_success_and_changed_pixels(self):
        labels = np.zeros(5)
        def block(gap, err):
            v = np.array(gap)
            f = np.full(len(v), float(err))
            return dict(mob=(v < 0).astype(float), mob_cos=-f, mob_gap=v, rmse=f, ssim=-f, dark_rmse=f,
                        contrast_rmse=f, stable_rmse=f)
        clean = block([3, 3, 3, -1, 4], 0)
        a = block([-1, 1, -3, -1, -2], 2)
        b = block([-9, -1, 1, -1, -2], 2)
        b["rmse"][-1] = 0
        z1 = block([1]*5, 1)
        z2 = block([-3, 1, 1, 1, 1], 1)
        rows, keep, _, _ = self.transfer.matched(clean, (a, z1), (b, z2), labels, "mob")
        self.assertEqual(keep.tolist(), [True, False, False, False, False])
        self.assertEqual(rows[0]["repair"], 1)
        self.assertEqual(rows[0]["strict"], 1)
        self.assertEqual(rows[1]["repair"], 0)
        self.assertEqual(rows[1]["closer"], 1)
        self.assertAlmostEqual(rows[0]["needed"], .25)
        self.assertAlmostEqual(rows[1]["needed"], .75)
        self.assertAlmostEqual(rows[1]["restored"], .5)
