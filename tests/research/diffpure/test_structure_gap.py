import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[3] / "scripts/research/diffpure"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from collect_structure_gap import variants
    from fit_structure_gap import describe, masked, project, METHODS
    from score_structure_gap import metrics


class TestStructureGap(unittest.TestCase):
    def test_constant_cell_mean(self):
        x = torch.rand(3, 1, 128, 128)
        edits = dict(variants(x, torch.Generator().manual_seed(51)))
        for key, v in edits.items():
            if key != "broad":
                torch.testing.assert_close(F.avg_pool2d(v, 4), F.avg_pool2d(x, 4))
            self.assertTrue((v >= 0).all() and (v <= 1).all())
        torch.testing.assert_close(
            (edits["matched"] - x).flatten(1).norm(dim=1),
            (edits["extremes"] - x).flatten(1).norm(dim=1),
        )

    def test_features_are_single_view(self):
        x = torch.rand(3, 1, 128, 128)
        v = describe(x)
        torch.testing.assert_close(v[1:2], describe(x[1:2]))
        self.assertEqual(v.shape, (3, 16, 32, 32))
        y = torch.cat([v, torch.ones_like(v[:, :1])], 1)
        for k in ("structure_clean", "level_clean", "structure_pair"):
            self.assertFalse(masked(y, METHODS[k][0])[:, 16].any())

    def test_output_and_projection(self):
        q = project(torch.randn(3, 1, 32, 32))
        desired = q - q[:1]
        idx = q[:1].flatten(1).topk(102, 1).indices.expand(3, -1)
        m = metrics(desired, desired[:1], q, desired, idx, 0.2)
        torch.testing.assert_close(m["remaining"][1:], torch.ones(2))
        self.assertLess(m["error"].abs().max().item(), 1e-5)
        m = metrics(q * 0.25, q[:1] * 0.25, q, desired, idx, 0.2)
        torch.testing.assert_close(m["remaining"][1:], torch.ones(2) * 0.25)
