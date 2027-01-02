"""Independent numerical checks against direct autograd and the VP update."""
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.mimicdiffusion import sampler as s


class SmallNet(nn.Module):
    def forward(self, x, t):
        return torch.tanh(x) * .75 + .0001 * t[:, None, None, None]


def test_registered_steps():
    t, a, b, prev, std, residual = s.schedule("cpu")
    assert t.tolist() == list(range(999, 0, -10))
    assert len([i for i in range(100) if s.Guidance().first <= i <= s.Guidance().last]) == 69
    torch.testing.assert_close(a.square()+b.square(), torch.ones_like(a))
    torch.testing.assert_close(prev.square()+std.square()+residual.square(), torch.ones_like(a))
    assert (prev[-1], std[-1], residual[-1]) == (1., 0., 0.)


@pytest.mark.parametrize("side,channels", [(32, 3), (128, 1)])
def test_public_matches_explicit_two_gradients(side, channels):
    torch.manual_seed(121)
    x = torch.randn(16, channels, side, side, requires_grad=True)
    target = torch.randn_like(x)
    root = torch.tensor(.14)
    clean = (x - x.detach().sin()) / root
    grads = []
    for factor in (1, 4):
        delta = F.interpolate(clean, scale_factor=factor) - F.interpolate(target, scale_factor=factor)
        objective = delta.norm(p=1, dim=1).mean()
        grads.append(torch.autograd.grad(objective, x, retain_graph=True)[0])
    torch.testing.assert_close(grads[0], grads[1], atol=1e-9, rtol=1e-6)
    actual = s.public_grad(clean, target, root, s.Guidance(), None)
    torch.testing.assert_close(actual, sum(3000 * root * v for v in grads))
    assert torch.equal(actual[:3], s.public_grad(clean[:3], target[:3], root, s.Guidance(), None))


def test_cubic_adjoint_and_gradient():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 12, 12, requires_grad=True)
    target = torch.randn_like(x)
    op = s.cubic_operator(12, x.device)
    high = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
    ref = F.interpolate(target, scale_factor=4, mode="bicubic", align_corners=False)
    torch.testing.assert_close(op @ x @ op.T, high, rtol=1e-5, atol=2e-6)
    expected = torch.autograd.grad((high-ref).abs().sum(), x)[0]
    torch.testing.assert_close(s.bicubic_pullback(x, target, op), expected, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("rule", ["sum", "spatial"])
def test_paper_is_full_jacobian(rule):
    torch.manual_seed(313)
    spec = s.Guidance(first=50, last=80, interpolation="bicubic", rule=rule)
    x = torch.randn(2, 1, 9, 9, requires_grad=True)
    target = torch.randn_like(x)
    root = torch.tensor(.8)
    model = s.MimicDiffusion(SmallNet(), 9, 1, spec)
    z, _ = model.prediction(x, torch.tensor(199.), root, torch.tensor(.6))
    cost = 0.
    for factor in (1, 4):
        def up(v):
            return F.interpolate(v, scale_factor=factor, mode="bicubic", align_corners=False)
        cost += (up(z)-up(target)).abs().sum() / ((9*factor)**2 if rule == "spatial" else 1.)
    manual = torch.autograd.grad(cost / root**4, x, retain_graph=True)[0]
    got = s.paper_grad(x, z, target, root, spec, s.cubic_operator(9, "cpu"), False)
    torch.testing.assert_close(got, manual, rtol=2e-5, atol=2e-5)


def test_shared_randomness_and_guidance_window():
    pur = s.MimicDiffusion(SmallNet(), 6, 1)
    x = torch.linspace(0, 1, 72).reshape(2, 1, 6, 6)
    def trace(image):
        states, guided = [], []
        def add(i, estimate, state, shift):
            states.append(state)
            if shift is not None:
                guided.append(i)
        raw = pur(image, seed=17, callback=add, raw=True)
        assert guided == list(range(21, 90))
        return raw, torch.stack(states)
    y, states = trace(x)
    _, other = trace(1-x)
    assert torch.equal(states[:21], other[:21])
    assert (states != other).any()
    assert torch.equal(y.clamp(0, 1), pur(x, seed=17))


def test_zero_local_gradient_is_explicit():
    x = torch.rand(2, 1, 8, 8, requires_grad=True)
    result = s.MimicDiffusion(SmallNet(), 8, 1)(x, seed=31, raw=True)
    dx, = torch.autograd.grad(result.sum(), x)
    assert torch.equal(dx, torch.zeros_like(x))


@pytest.mark.parametrize("shape", [(1, 3, 16, 16), (2, 1, 32, 32), (0, 1, 16, 16)])
def test_rejects_wrong_images(shape):
    model = s.MimicDiffusion(SmallNet(), 16, 1)
    with pytest.raises(ValueError):
        model(torch.ones(shape))
    with pytest.raises(ValueError):
        model(torch.full((2, 1, 16, 16), float("nan")))


@pytest.mark.parametrize("kwargs", [{"rule": "other"}, {"rho": 0}, {"last": 101}, {"rule": "sum"}])
def test_rejects_bad_guidance(kwargs):
    with pytest.raises(ValueError):
        s.Guidance(**kwargs)
