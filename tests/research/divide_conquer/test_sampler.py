"""Standalone CPU tests. Numerical comparison with the release is in scripts/.../parity.py."""
import pytest
import torch
from torch import nn

from advpur.research.divide_conquer import sampler as dc


class Spy(nn.Module):
    def __init__(self, doubled=False):
        super().__init__()
        self.steps, self.doubled = [], doubled

    def forward(self, x, t):
        self.steps.append(int(t[0]))
        if self.doubled:
            return torch.cat((x*.1, x+100), dim=1)
        return x*.1


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(1, 5):
            setattr(self, f"layer{i}", nn.Sequential(nn.Identity()))

    def forward(self, x):
        for tap in dc.taps(self):
            x = tap(x)
        m = x.flatten(1).mean(1)
        return torch.stack((m, -m), 1)


def test_times_and_boundary_use_destination():
    plan = dc.Plan()
    assert len(plan.pairs) == 100
    assert plan.pairs[49:51] == ((102, 100, True), (100, 98, False))
    assert plan.pairs[-1] == (2, 0, False)
    spy = Spy()
    x = torch.rand(2, 1, 8, 8)
    dc.sample(spy, x, dc.Plan(grid=10), torch.ones_like(x))
    assert spy.steps == [203, 100]
    for kwargs in (dict(high=100), dict(grid=21), dict(jumps=-1), dict(threshold=1.01)):
        with pytest.raises(ValueError):
            dc.Plan(**kwargs)


def test_energy_union_flat_layer_hooks_and_shift():
    x = torch.tensor([[[[1., .8], [.5, 0.]]], [[[1., 1.], [1., 1.]]]])
    reader = Reader().eval()
    heat = dc.attention(reader, x)
    assert torch.allclose(heat[0], x[0].square()) and not heat[1].any()
    base = dc.select(heat, dc.Plan())
    shift = dc.select(heat, dc.Plan(mode="shift"))
    assert base.sum() == shift.sum() == 1 and (base*shift).sum() == 0
    assert torch.all(dc.select(heat, dc.Plan(fraction=.5)).flatten(1).sum(1) == 2)
    assert all(not tap._forward_hooks for tap in dc.taps(reader))


def test_full_mask_without_extra_noise_equals_uniform_and_drops_variance():
    x = torch.rand(2, 1, 11, 11)
    torch.manual_seed(3)
    a = dc.sample(Spy(), x, dc.Plan(mode="full", jumps=0), torch.ones_like(x))
    torch.manual_seed(3)
    b = dc.sample(Spy(doubled=True), x, dc.Plan(mode="uniform"))
    assert torch.equal(a, b) and a.min() >= 0 and a.max() <= 1


def test_fixed_randomness_directional_derivative_including_exterior():
    gen = torch.Generator().manual_seed(686)
    x = (.4+.2*torch.rand(1, 1, 6, 6, generator=gen)).requires_grad_(True)
    direction = torch.randn(x.shape, generator=gen)
    mask = torch.zeros_like(x)
    mask[..., :3] = 1.
    def at(t):
        torch.manual_seed(199)
        return dc.sample(Spy(), x+t*direction, dc.Plan(), mask).sum()
    grad = torch.autograd.grad(at(0), x)[0]
    assert all((grad*m).norm() > 0 for m in [mask, 1-mask])
    with torch.no_grad():
        finite = (at(.0005)-at(-.0005))/.001
    torch.testing.assert_close(finite, (grad*direction).sum(), atol=.015, rtol=.01)


def test_defense_recomputes_discrete_selector_on_current_input():
    reader = Reader().eval()
    model = dc.Defense(reader, Spy(), dc.Plan(grid=10))
    x = torch.zeros(3, 1, 6, 6)
    x[:, :, 2, 1] = 1.
    assert torch.equal(model.mask(x), x)
    assert torch.equal(model.mask(x.flip(-1)), x.flip(-1))
    v = (.25+.5*x).requires_grad_()
    val = model(v)
    grad = torch.autograd.grad(val[:, 0].sum(), v)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_empty_mask_erases_every_earlier_local_step():
    # Two epsilon predictors that differ at every forward call above t=105.
    # The last exterior redraw at 102 and three jumps erase all earlier states
    # only when nothing is retained by the mask.
    class Biased(nn.Module):
        def forward(self, x, t):
            return .1*x + (t > 105).view(-1, 1, 1, 1)*.2
    x = torch.full((2,1,6,6), .5)
    for mode, same in (("empty",True), ("full",False)):
        plan = dc.Plan(mode=mode)
        mask = dc.select(x, plan)
        torch.manual_seed(2024)
        first = dc.sample(Spy(), x, plan, mask)
        torch.manual_seed(2024)
        second = dc.sample(Biased(), x, plan, mask)
        assert torch.equal(first, second) == same
