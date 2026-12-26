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
        cls.spatial = importlib.import_module("spatial_readout")
        cls.grid = importlib.import_module("spatial_table")

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.saved
        for key in set(sys.modules)-cls.previous:
            file = getattr(sys.modules.get(key), "__file__", None)
            if file and "scripts/research/diffpure" in Path(file).as_posix():
                sys.modules.pop(key, None)

    def test_fixed_development_and_test_decoder_panels(self):
        run = self.grid.run
        for dev, count in ((True, 15), (False, 8)):
            panels = [run.methods(mode, dev) for mode in run.spatial.MODES]
            keys = [k for entry in panels for k in entry]
            self.assertEqual(len(keys), count)
            self.assertEqual(len(keys), len(set(keys)))
            available = set(keys) | {"integrated"}
            pairs = run.compare(dev=dev)
            self.assertTrue(all(k != r and k in available and r in available for k, r in pairs))
            self.assertEqual(len(pairs), len(set(tuple(p) for p in pairs)))
        self.assertNotIn("grid_delta_mean", run.methods("delta"))
        self.assertIn("grid_delta_roll", run.methods("delta"))

    def test_development_joint_requires_wrong_input_and_all_five(self):
        labels = np.zeros(3)
        base = dict(res=np.array([0, 2, 1]), rmse=np.ones(3), ssim=np.zeros(3),
                    dark_rmse=np.ones(3), stable_rmse=np.ones(3), contrast_rmse=np.ones(3))
        restored = dict(res=np.zeros(3), rmse=np.zeros(3), ssim=np.ones(3), dark_rmse=np.zeros(3),
                        stable_rmse=np.zeros(3), contrast_rmse=np.array([0., 0., 1.]))
        out = self.grid.measure(labels, base, restored, "res")
        self.assertEqual(out["correct"].tolist(), [True, True, True])
        self.assertEqual(out["gained"].tolist(), [False, True, True])
        self.assertEqual(out["five"].tolist(), [True, True, False])
        self.assertEqual(out["joint"].tolist(), [False, True, False])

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

    def test_linear_probe_is_shared_across_space_and_pairs_are_class_restricted(self):
        import torch
        rng = torch.Generator().manual_seed(17)
        x = torch.randn(4, 5, 8, 8, generator=rng)
        y = torch.cat((2*x[:, :2]+.3, x[:, 2:3]*0+.1), 1)
        w, b = self.spatial.train(x, y, .000001)
        out = torch.nn.functional.conv2d(x, w, b)
        torch.testing.assert_close(out, y, rtol=2e-5, atol=2e-5)
        shifted = torch.nn.functional.conv2d(x.roll(2, 2), w, b)
        torch.testing.assert_close(shifted, out.roll(2, 2))
        labels = torch.tensor([0, 0, 1, 1])
        q = torch.eye(4)
        q[2] = q[0]
        self.assertEqual(self.spatial.identify(q, q, labels)[1].tolist(), [1, 1, 1, 1])
        q[1] = q[0]
        self.assertEqual(self.spatial.identify(q, q, labels)[1].tolist(), [2, 2, 1, 1])
        with self.assertRaises(ValueError):
            self.spatial.train(x, y[:3])
