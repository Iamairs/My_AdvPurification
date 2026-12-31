"""CPU 数值与梯度核对，合成输入仅用于实现检查。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from advpur.research.local_reliability import protocol as p, sampler as s


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.times = []

    def forward(self, state, t):
        self.times.append(t[0].item())
        return torch.cat((.3*state.sin()+.003*t[:, None, None, None], state*150), dim=1)


def process():
    alpha = np.cumprod(1.-np.linspace(1.e-4, .02, 1000))
    return SimpleNamespace(alphas_cumprod=alpha, model_mean_type=SimpleNamespace(name="EPSILON"),
                           rescale_timesteps=False, timestep_map=range(1000), num_timesteps=1000,
                           sqrt_recip_alphas_cumprod=(1/alpha)**.5, sqrt_recipm1_alphas_cumprod=(1/alpha-1)**.5)


def inputs():
    generator = torch.Generator().manual_seed(2)
    u = torch.rand((2, 1, 12, 14), generator=generator, dtype=torch.float64)
    z = torch.randn(u.shape, generator=generator, dtype=u.dtype)
    return .3+.4*u, z


def test_plain_equals_reference_and_count():
    net = Counter()
    chain = s.Purifier(net, process())
    x, z = inputs()
    y = chain(x, z, s.Plan(stage="plain", field="uniform"))
    assert net.times == list(range(19, -1, -1))
    ref = s.Schedule(chain.process).run(lambda q, t, i: net(q, t), x, z)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    net.times.clear()
    chain(x, z)
    assert net.times == [0, 0, 1, 1]+list(range(19, -1, -1))


def test_symmetry_and_controls():
    net = s.Purifier(Counter(), process())
    x, z = inputs()
    plan = s.Plan()
    a = net.observe(x, z, plan)
    b = net.observe(x, -z, plan)
    assert torch.equal(a.first, b.first) and torch.equal(a.second, b.second)
    assert torch.equal(a.odd, -b.odd)
    value = s.amplitude(x, a, plan)
    assert (value >= 0).all() and (value <= 1).all()
    assert torch.equal(s.amplitude(x, a, s.Plan(field="shift")), s.shifted(value))
    for field in ("shift", "rms", "bright"):
        matched = s.amplitude(x, a, s.Plan(field=field))
        torch.testing.assert_close(value.square().mean((1, 2, 3)), matched.square().mean((1, 2, 3)))
    assert torch.equal(s.direction(a, s.Plan(reference="shift")), s.shifted(s.direction(a, plan)))
    assert torch.equal(net.run(x, z, plan, a), net(x, z))
    assert torch.equal(net(x, z)[:1], net(x[:1], z[:1]))
    torch.testing.assert_close(s.direction(a, s.Plan(reference="positive")), a.second+a.odd)


def test_counterexample_and_zero():
    x, _ = inputs()
    for signal in [-x, x*0]:
        ref = s.Response(x, signal, x)
        assert s.projected(ref, 5).count_nonzero() == 0
        assert s.risk_amplitude(ref, 5).count_nonzero() == 0
    zero = torch.zeros_like(x, requires_grad=True)
    w = s.risk_amplitude(s.Response(zero, zero, zero), 5)
    assert torch.autograd.grad(w.sum(), zero)[0].isfinite().all()


def test_equal_nominal_dose():
    board = s.Schedule(process(), 20)
    assert sum(s.weights(board, 1)) == pytest.approx(1.)
    assert sum(s.weights(board, .5)) == pytest.approx(1.59457048)
    for power in (0., 1., 2.):
        plan = s.Plan(power=power, match_mass=True)
        assert s.path_gain(board, plan)*sum(s.weights(board, power)) == pytest.approx(sum(s.weights(board, .5)))


def test_explicit_x0_shift_and_zero_drift():
    model = Counter()
    chain = s.Purifier(model, process())
    x, z = inputs()
    board = s.Schedule(chain.process)
    plan = s.Plan()
    ref = chain.observe(x, z, plan)
    start = board.start(x, z*s.amplitude(x, ref, plan))
    for j, t in enumerate(board.grid):
        a, b = board.ab[t]
        _, clean = board.advance(start, chain.epsilon(start, t), j)
        # 无截断的小信号区，大于零的修正必须加在干净估计上。
        clean = clean+2*s.direction(ref, plan)*((b/a)/board.sigma)**.5
        assert clean.abs().max() < 1
        ap, bp = board.ab[board.grid[j+1]] if j+1 < len(board.grid) else (1., 0.)
        start = ap*clean+bp*(start-a*clean)/b
    torch.testing.assert_close(chain(x, z), .5+.5*start)
    assert torch.equal(chain(x, z, s.Plan(scale=0.)), chain(x, z, s.Plan(stage="plain")))


def test_input_gradient_checkpoint_and_finite_difference():
    x, z = inputs()
    x.requires_grad_(True)
    results = []
    for use in (True, False):
        model = s.Purifier(Counter(), process(), use_checkpoint=use)
        value = (model(x, z)*z).mean()
        results.append(torch.autograd.grad(value, x)[0])
    torch.testing.assert_close(*results, rtol=0, atol=0)
    eps = 1.e-6
    with torch.no_grad():
        fd = ((model(x+eps*z, z)-model(x-eps*z, z))*z).mean()/(2*eps)
    assert results[0].isfinite().all() and results[0].norm() > 0
    torch.testing.assert_close(fd, (results[0]*z).sum(), rtol=1.e-5, atol=1.e-6)


@pytest.mark.parametrize("spec", [dict(window=2), dict(level=19), dict(probe=0), dict(field="unknown"),
                                  dict(stage="end", match_mass=True), dict(scale=float("nan"))])
def test_invalid(spec):
    with pytest.raises(ValueError):
        s.Plan(**spec)


def test_declared_controls():
    opts, plans = p.settings()
    assert opts["seed"]["test"] == 101010
    x, z = inputs()
    model = s.Purifier(Counter(), process())
    for plan in plans.values():
        y = model(x, z, plan)
        assert y.shape == x.shape and y.isfinite().all() and y.min() >= 0 and y.max() <= 1


def test_followup_estimates_and_gradient():
    from advpur.research.local_reliability import refinement as f
    x, z = inputs()
    x.requires_grad_(True)
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    actual = f.positive_only(chain, x, z)
    expected = chain(x, z, s.Plan(reference="positive", field="uniform"))
    torch.testing.assert_close(actual, expected, atol=1.e-12, rtol=1.e-12)
    obs = chain.observe(x, z, s.Plan())
    for name in ("matched_even", "matched_random"):
        torch.testing.assert_close(f.norm(f.substitute(obs, z, name)), f.norm(obs.second+obs.odd))
    torch.testing.assert_close(f.norm(f.substitute(obs, z, "matched_z")-obs.second), f.norm(obs.odd))
    for name in (*f.FUSIONS, *f.DIRECTIONS):
        result = f.refine(chain, x, z, name)
        gradient = torch.autograd.grad(result.sum(), x)[0]
        assert gradient.isfinite().all() and gradient.norm() > 0
        assert result.shape == x.shape and result.min() >= 0 and result.max() <= 1


def test_response_mask_replay():
    from advpur.research.local_reliability import refinement as f
    x = inputs()[0].float()
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    with torch.no_grad():
        torch.manual_seed(161)
        masks = f.response_masks(chain, x, torch.randn_like(x))
        assert torch.equal(s.shifted(masks["response15"]), masks["shift_response15"])
        for m in masks.values():
            assert (m.flatten(1).sum(1) == int(.15*x[0].numel())).all()
        torch.manual_seed(161)
        direct = f.dc.sample(chain.model, x, f.dc.Plan(fraction=.15), masks["response15"])
        next_draw = torch.randn_like(x)
        torch.manual_seed(161)
        replay = f.dc_with_response(chain, x, "response15")
        assert torch.equal(direct, replay)
        assert torch.equal(next_draw, torch.randn_like(x))


def test_exchange_and_decomposition():
    from advpur.research.local_reliability import coupling as c, refinement as f

    x, z = inputs()
    x.requires_grad_(True)
    net = Counter()
    path = s.Purifier(net, process(), use_checkpoint=False)
    other = s.Purifier(Counter(), process(), use_checkpoint=False)
    expected = c.exchange(path, path, x, z)
    assert net.times == [1]+list(range(19, -1, -1))
    torch.testing.assert_close(c.exchange(other, path, x, z), expected, rtol=0, atol=0)
    assert other.model.times == [1]
    obs = path.observe(x, z, c.PLAN)
    pos, neg = c.residual(path, x, z), c.residual(path, x, -z)
    torch.testing.assert_close((pos+neg)*.5, obs.second)
    torch.testing.assert_close((pos-neg)*.5, obs.odd)
    checks = c.controls(path, x, z, c.CONTROLS, plus=expected)
    torch.testing.assert_close(checks["symmetric"], c.controls(path, x, -z, ["symmetric"])["symmetric"])
    torch.testing.assert_close(checks["mirror"], f.positive_only(path, x, -z))
    torch.testing.assert_close(checks["shift_even"], c.inject(path, x, z, s.shifted(obs.second)+obs.odd))
    torch.testing.assert_close(checks["shift_odd"], c.inject(path, x, z, obs.second+s.shifted(obs.odd)))
    for y in checks.values():
        grad = torch.autograd.grad(y.mean(), x, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
    with pytest.raises(ValueError):
        c.controls(path, x, z, ["unknown"])


def test_transfer_plan():
    from scripts.research.local_reliability import transfer
    assert transfer.settings()["level"] == 20


def test_last_image_energy_and_replay():
    from advpur.research.local_reliability import fidelity as f

    x, z = inputs()
    x.requires_grad_(True)
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    obs = chain.observe(x, z, s.Plan())
    q = chain(x, z, s.Plan(stage="probe", scale=2.))
    pos = f.c.positive_only(chain, x, z)
    neg = f.c.positive_only(chain, x, -z)
    amps = {}
    for method in f.PLANS:
        change = f.residual(x, q, pos, neg, z, obs.odd, method)
        amps[method] = f.f.norm(change)
        y = f.purify(chain, x, z, method)
        torch.testing.assert_close(y, (q+change).clamp(0, 1), atol=1.e-12, rtol=1.e-12)
        grad = torch.autograd.grad(y.mean(), x)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
    for methods in (f.LIMIT[:3], f.LIMIT[3:]+f.GAUSSIAN[1:], f.SPATIAL[:6]+("matched_dark",), f.SPATIAL[6:]):
        for name in methods[1:]:
            torch.testing.assert_close(amps[name], amps[methods[0]])
    with pytest.raises(ValueError):
        f.purify(chain, x, z, "missing")


def test_wide_inference_matches_the_comparison():
    from scripts.research.local_reliability import purify, strength

    x, z = inputs()
    x.requires_grad_(True)
    net = Counter()
    chain = s.Purifier(net, process(), use_checkpoint=False)
    for name, count in (("direct120", 20), ("wide120", 24)):
        net.times.clear()
        y = purify.apply(chain, x, z, name)
        assert len(net.times) == count and net.times[-20] == 119 and net.times[-1] == 0
        torch.testing.assert_close(y, chain(x, z, strength.PLANS[name]), rtol=0, atol=0)
        gradient = torch.autograd.grad(y.sum(), x)[0]
        assert gradient.isfinite().all() and gradient.norm() > 0
