"""低噪观测、同权重路径和位移不依赖的 Haar 能量核查。"""
import numpy as np
import pytest
import torch

from advpur.research.local_reliability import adaptive as a, balance, path_control as pc, residual_scales, sampler as s
from test_local_reliability import Counter, inputs, process


def test_observable_inner_product_and_risk():
    x, z = inputs()
    net = s.Purifier(Counter(), process(), use_checkpoint=False)
    u, v = (a.observe(net, x, sign*z, 12) for sign in (1, -1))
    torch.testing.assert_close(u.even, v.even)
    torch.testing.assert_close(u.odd, -v.odd)
    stats = balance.statistics(u, z, balance.sigma(net, 12))
    expected = (u.correction*v.correction).flatten(1).mean(1)*255.**2
    torch.testing.assert_close(stats["agreement"], expected)
    torch.testing.assert_close(stats["observed"], .5*255.**2*(
        u.correction.square()+v.correction.square()).flatten(1).mean(1))
    for name, val in balance.statistics(v, -z, balance.sigma(net, 12)).items():
        torch.testing.assert_close(stats[name], val)
    with pytest.raises(ValueError):
        a.observe(net, x, z, 120)


@pytest.mark.parametrize("level", [20, 60, 120])
def test_positive_path_is_exactly_the_prior_comparison(level):
    x, z = inputs()
    net = s.Purifier(Counter(), process(), use_checkpoint=False)
    x.requires_grad_(True)
    ref = net(x, z, s.Plan(prior="direct75_120", level=level, field="uniform", reference="positive"))
    out = pc.run(net, x, z, pc.PathSpec(level))
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    grad = torch.autograd.grad(out.sum(), x)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    plain = pc.run(net, x, z, pc.PathSpec(level, scale=0))
    torch.testing.assert_close(plain, net(x, z, s.Plan(level=level, stage="plain", field="uniform")))
    with pytest.raises(ValueError):
        pc.PathSpec(level, scale=np.nan)


def test_shift_free_haar_energy_and_symmetry():
    x, z = inputs()
    mean = torch.nn.functional.avg_pool2d(x.square(), 2, 1).flatten(1).mean(1)
    torch.testing.assert_close(residual_scales.moments(x).sum(1), mean)
    for y in (x.flip(-2), x.flip(-1), x.transpose(-1, -2)):
        torch.testing.assert_close(residual_scales.moments(y), residual_scales.moments(x))
    v = residual_scales.balance(a.Probe(x, .5*z), z, .5)
    torch.testing.assert_close(v, residual_scales.moments(x)*255.**2)
