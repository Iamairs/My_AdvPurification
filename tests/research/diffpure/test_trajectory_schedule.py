import unittest

import torch
from torch import nn
from unittest.mock import patch

from advpur.common.models.diffusion import DiffusionPurifier
from advpur.research.diffpure import trajectory_schedule as schedule
from advpur.research.diffpure.trajectory_reference import trajectory
from .test_trajectory_reference import Process


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.fc = nn.Linear(2, 2, bias=False).double()
        with torch.no_grad():
            self.backbone.fc.weight.copy_(torch.eye(2))
        self.backbone.requires_grad_(False)
        self.normalize = self.backbone.conv1 = self.backbone.bn1 = nn.Identity()
        self.backbone.relu = self.backbone.maxpool = nn.Identity()
        self.backbone.layer1 = self.backbone.layer2 = nn.Identity()
        self.backbone.layer3 = self.backbone.layer4 = nn.Identity()
        self.backbone.avgpool = nn.AdaptiveAvgPool2d(1)


class TestSchedule(unittest.TestCase):
    def setUp(self):
        self.net = Tiny()
        self.x = torch.tensor([[[[.25]], [[.70]]]], dtype=torch.double, requires_grad=True)
        self.noise = torch.zeros_like(self.x)
        self.pur = DiffusionPurifier(nn.Identity(), Process(), {},
                                     dict(noise_steps=180, sampling_steps=20, sampler="ddim"))

    @staticmethod
    def reference(net, img):
        return img.flatten(1).flip(1), img.new_full((len(img),), .1)

    def test_positions_and_budget(self):
        for name, count in zip(("B2", "B3", "B4", "B5", "B6"), (4, 10, 20, 20, 20)):
            values = schedule.weights(name)
            self.assertAlmostEqual(sum(values), 6)
            self.assertEqual([i for i, v in enumerate(values) if v], list(range(20-count, 20)))
            with patch.object(schedule, "steer", wraps=schedule.steer) as spy, torch.no_grad():
                schedule.guided(self.pur, self.net, self.reference, self.x, self.noise, name)
                self.assertEqual(spy.call_count, count)
        with self.assertRaises(ValueError):
            schedule.weights("bad")

    def test_first_target_and_endpoint(self):
        first, _, end = trajectory(self.pur, self.x, self.noise)
        expected = self.reference(self.net, first)[0]
        for i in range(7):
            with patch.object(self, "reference", wraps=self.reference) as ref:
                z, target, gain = schedule.guided(self.pur, self.net, ref, self.x, self.noise, f"B{i}")
                self.assertEqual(ref.call_count, 1)
            torch.testing.assert_close(target, expected)
            if i == 0:
                torch.testing.assert_close(z, end, rtol=0, atol=0)
            elif i == 1:
                torch.testing.assert_close(z, schedule.refine(self.net, end, target, gain))
            else:
                self.assertGreater(float((z-end).abs().max().detach()), 0)

    def test_conflict_blocks_update(self):
        def disagree(net, img):
            return img.flatten(1).flip(1), img.new_full((len(img),), -.2)

        z, _, gain = schedule.guided(self.pur, self.net, disagree, self.x, self.noise, "B6")
        self.assertEqual(gain.item(), 0)
        torch.testing.assert_close(z, trajectory(self.pur, self.x, self.noise)[2])

    def test_outer_derivative_with_first_step_dependence(self):
        def run(x):
            return schedule.guided(self.pur, self.net, self.reference, x, self.noise, "B6")[0]
        self.assertTrue(torch.autograd.gradcheck(run, (self.x,), atol=1e-5, rtol=1e-4))
        with torch.no_grad():
            direct = run(self.x)
        torch.testing.assert_close(run(self.x), direct)
