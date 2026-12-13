import itertools

import pytest
import torch
from torch import nn

from advpur.common.models.diffusion import DiffusionPurifier, build_diffusion
from advpur.research.sar_structure.observation_constraints import (
    ObservationConstraintPurifier, certified_bounds, project_relations, relation_coefficients,
)


def test_interval_bounds_equal_all_pixel_corners():
    y = torch.tensor([[[[.01, .8], [.4, .99]]]], dtype=torch.float64)
    _, lo, hi = certified_bounds(y, 8 / 255)
    corners = []
    for bits in itertools.product((0, 1), repeat=4):
        signs = torch.tensor(bits).reshape_as(y) * 2 - 1
        corners.append(relation_coefficients((y + signs * (8 / 255)).clamp(0, 1))[1])
    torch.testing.assert_close(lo, torch.stack(corners).amin(0))
    torch.testing.assert_close(hi, torch.stack(corners).amax(0))


@pytest.mark.parametrize('mode', ['minimum', 'copy'])
def test_project_preserves_predicted_mean_and_free_coefficients(mode):
    y = torch.tensor([[[[.8, .1], [.7, .2]]]], dtype=torch.float64)
    pred = torch.tensor([[[[.2, .6], [.3, .7]]]], dtype=torch.float64, requires_grad=True)
    result = project_relations(pred, y, 8 / 255, mode)
    mean, coeff = relation_coefficients(result)
    pmean, pc = relation_coefficients(pred)
    _, lo, hi = certified_bounds(y, 8 / 255)
    torch.testing.assert_close(mean, pmean)
    assert torch.all(coeff[lo > 0] >= lo[lo > 0] - 1e-12)
    assert torch.all(coeff[hi < 0] <= hi[hi < 0] + 1e-12)
    free = (lo <= 0) & (hi >= 0)
    torch.testing.assert_close(coeff[free], pc[free])
    result.square().sum().backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_unknown_or_satisfied_relations_pass_without_changing_coefficients():
    y = torch.rand(3, 1, 8, 8, dtype=torch.float64)
    torch.testing.assert_close(project_relations(y, y, 8 / 255), y, rtol=0, atol=3e-16)
    pred = torch.randn_like(y)
    torch.testing.assert_close(project_relations(pred, y, 1), pred, rtol=0, atol=6e-16)


def test_disabled_hook_exact_sampler_regression_and_input_gradient():
    from advpur.common.models.upstream import guided_package
    _, factory = guided_package()
    process = factory.create_gaussian_diffusion(steps=1000, learn_sigma=True,
        noise_schedule='linear', timestep_respacing='')

    class Zero(nn.Module):
        def forward(self, x, t):
            return torch.cat((x * 0, x * 0), dim=1)

    cfg = dict(image_size=8, in_channels=1)
    settings = dict(noise_steps=60, sampling_steps=4, rounds=1, sampler='ddim',
                    resize_to_model=False, gradient_checkpointing=False)
    base = DiffusionPurifier(Zero(), process, cfg, settings)
    candidate = ObservationConstraintPurifier(Zero(), process, cfg, settings, constraint='none',
        telemetry=lambda *args: None)
    x = torch.rand(2, 1, 8, 8, requires_grad=True)
    torch.manual_seed(42)
    expected = base(x)
    torch.manual_seed(42)
    actual = candidate(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    candidate.constraint = 'step'
    result = candidate(x)
    gradient = torch.autograd.grad(result.sum(), x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
