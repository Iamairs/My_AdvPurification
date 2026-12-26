import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn


class TestSharedEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = list(sys.path)
        cls.previous = set(sys.modules)
        scripts = Path(__file__).resolve().parents[3]/"scripts/research/diffpure/shared_restore"
        sys.path.insert(0, str(scripts))
        cls.cross = importlib.import_module("cross_reader")
        cls.frozen = importlib.import_module("frozen")
        cls.rep = importlib.import_module("representation")
        cls.replay = importlib.import_module("replay")
        cls.generation = importlib.import_module("generate_joint")
        cls.explain = importlib.import_module("explain")
        cls.explain_table = importlib.import_module("explain_table")

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.saved
        for key in set(sys.modules)-cls.previous:
            module = sys.modules.get(key)
            file = getattr(module, "__file__", None)
            if file and "scripts/research/diffpure" in Path(file).as_posix():
                sys.modules.pop(key, None)

    def test_exact_instance_beats_same_class_and_ties_count_as_failure(self):
        net = nn.Sequential(nn.Flatten(), nn.Linear(3, 10))
        x = torch.eye(3)[:, None, None, :]
        labels = torch.tensor([2, 2, 2])
        logits, vec = self.rep.readout(net, x)
        torch.testing.assert_close(logits, net(x))
        score = self.rep.metrics({"res": net}, {"res": vec}, x, labels, torch.arange(3))
        self.assertEqual(score["res_rank"].tolist(), [1, 1, 1])
        vec[2] = vec[1]
        score = self.rep.metrics({"res": net}, {"res": vec}, x, labels, torch.arange(3))
        self.assertEqual(score["res_rank"].tolist(), [1, 2, 3])
        self.assertEqual(len(net[1]._forward_pre_hooks), 0)

    def test_replay_does_not_replace_the_differentiable_path(self):
        runner = self.replay.ExactReplay(lambda x: dict(v=x+1))
        value = torch.rand(3, 5)
        with self.assertRaises(ValueError):
            runner(value)
        with torch.no_grad():
            torch.testing.assert_close(runner(value)["v"], value+1)
        self.assertEqual(runner.calls, 0)

    def test_no_forward_condition_without_trained_feedback(self):
        from types import SimpleNamespace
        model = SimpleNamespace(feedback=False)
        self.assertEqual(self.generation.validate(model, {"restore": dict(source="off")}), {"off"})
        with self.assertRaises(ValueError):
            self.generation.validate(model, {"restore": dict(source="pair")})
        with self.assertRaises(ValueError):
            self.generation.validate(model, {"restore": dict(source="off", label=2)})

    def test_interventions_remove_equal_energy_and_bound_toward(self):
        torch.manual_seed(9)
        x = torch.rand(3, 1, 128, 128)
        z = (x+.04*torch.randn_like(x)).clamp(0, 1)
        clean = (x+.03*torch.randn_like(x)).clamp(0, 1)
        support = torch.zeros_like(x, dtype=torch.bool)
        support[:, :, 30:42, 18:31] = True
        parts, info = self.explain.components(x, z, clean, support)
        torch.testing.assert_close(info["matched"], info["shift"], rtol=2e-5, atol=1e-5)
        self.assertTrue((info["matched"] > 0).all())
        self.assertTrue(((parts["toward"]-clean).abs() <= (x-clean).abs()+1e-7).all())
        self.assertLess(float(((z-parts["withdraw_matched"])*(z-parts["withdraw_shift"])).abs().max()), 1e-7)
        self.assertEqual(set(parts), set(self.explain_table.PARTS))

    def test_projection_and_bootstrap_units(self):
        y = np.array([0, 1, 0, 1])
        values = {("res_"+k): np.array([0, 1, 1, 0]) for k in self.explain_table.PARTS}
        values.update(res_raw=1-y, res_full=y, res_gap_withdraw_shift=y, res_gap_withdraw_matched=y)
        _, changes = self.explain_table.contrasts(values, "res", y)
        np.testing.assert_array_equal(changes["full_minus_raw"], np.full(len(y), 100))
        np.testing.assert_array_equal(changes["contribution_toward"]+changes["contribution_rest"], 100*np.ones(4))
        pairs = self.cross.tables.paired_weights(y, repetitions=30)
        np.testing.assert_allclose(pairs[:, y == 1].sum(1), .5)
        raw = dict(rmse=np.array([5., 8.]))
        out = dict(rmse=np.array([3., 4.]), displacement=np.array([2., 4.]))
        _, cos, ok = self.cross.alignment.geometry(raw, out)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(cos, 1.)

    def test_source_average_preserves_pairing(self):
        y = np.array([0, 1, 2, 3])
        first = {k: y.copy() for k in self.cross.NAMES}
        first.update({k: np.ones(4) for k in self.cross.tables.PRIMARY})
        values = {(rt, "restored"): dict(first) for rt in self.cross.ROUTES}
        values["mob8_pgd", "restored"]["mob"] = y+1
        table = self.cross.combined(values, y)
        condition = {(r["source"], r["route"]): r for r in table}
        self.assertEqual(condition["same", "pgd"]["external"], 100.)
        self.assertEqual(condition["own", "pgd"]["external"], 75.)
        self.assertEqual(condition["own", "pgd"]["fresh"], 100.)
