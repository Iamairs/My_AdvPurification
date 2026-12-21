"""Independence of probe inputs, long-wave and trajectory tap checks."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parents[3] / "scripts/research/diffpure"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from collect_trajectory_information import observe, PICKS
    from probe_trajectory_information import MASKS, Probe, features, long


class DummyProcess:
    def q_sample(self, x, t, noise):
        return x + noise

    def p_mean_variance(self, model, state, t, **kwargs):
        return {"pred_xstart": state * 0.9}


class MockPurifier:
    def __init__(self):
        self.process = DummyProcess()

    def _reverse(self, x):
        for i in reversed(range(20)):
            t = torch.full((len(x),), i)
            x = self.process.p_mean_variance(None, x, t)["pred_xstart"]
        return x


class TestInformation(unittest.TestCase):
    def test_tap_does_not_change_reverse(self):
        pur = MockPurifier()
        image = torch.ones(2, 1, 128, 128)
        original = pur.process.p_mean_variance
        obs, ticks = observe(pur, image, torch.zeros_like(image))
        assert ticks == list(reversed(range(20)))
        self.assertEqual(original, pur.process.p_mean_variance)
        torch.testing.assert_close(
            obs["z"], (1 + pur._reverse(image)) / 2, rtol=0, atol=0
        )
        torch.testing.assert_close(
            obs["frames"][0, :, 0, 0], torch.tensor([(1 + 0.9**k) / 2 for k in PICKS])
        )

    def test_feature_visibility(self):
        zero = torch.zeros(1, 1, 128, 128)
        noise = torch.zeros(1, 1, 32, 32)
        base = dict(x=zero, z=zero, frames=noise.expand(-1, 5, -1, -1))
        for key, m in MASKS.items():
            mask = torch.tensor(m).view(1, -1, 1, 1)

            def visible(view, eps=noise):
                return bool((features(view, eps) * mask).any())

            self.assertEqual(
                visible(dict(base, frames=base["frames"] + 1)), key in "CE"
            )
            self.assertEqual(visible(base, noise + 1), key in "DE")
            self.assertFalse(visible(base))

    def test_single_image_and_band(self):
        net = Probe().eval()
        x = torch.randn(2, 8, 32, 32)
        with torch.no_grad():
            result = net(x)
            torch.testing.assert_close(result[:1], net(x[:1]), rtol=0, atol=1e-5)
            torch.testing.assert_close(long(result), result, rtol=0, atol=1e-5)
            self.assertLess(float(result.mean((-2, -1)).abs().max()), 1e-5)
