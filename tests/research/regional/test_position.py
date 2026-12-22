import torch

from advpur.research.regional.position import (
    equivalent_time,
    position_controls,
    time_variance,
)
from advpur.research.regional.routing import allocate


def test_nominal_noise_power_inverse_and_gradient():
    alpha = torch.cumprod(1 - torch.linspace(0.0001, 0.02, 1000), 0)
    a = torch.tensor([0.0, 1.0, 12.5, 60.0, 90.0, 149.01, 240.0]).view(-1, 1, 1, 1)
    torch.testing.assert_close(equivalent_time(a, alpha), a)
    torch.testing.assert_close(
        time_variance(a[1], alpha), torch.full_like(a[1], 1 - alpha[0])
    )
    w = allocate(torch.randn(2, 1, 8, 8), (32, 32)).requires_grad_()
    static = allocate(torch.randn(1, 1, 8, 8), (32, 32))
    g = torch.tensor([0.1, 0.98]).view(-1, 1, 1, 1).requires_grad_()
    controls = position_controls(g, w, static, alpha)
    t = 1 + 149 * g + 60 * g * w
    torch.testing.assert_close(controls["rotated"].flip((-1, -2)), t)
    torch.testing.assert_close(controls["template"].mean((2, 3)), t.mean((2, 3)))
    v = controls["same_power"]
    torch.testing.assert_close(
        time_variance(t, alpha).mean((2, 3)),
        time_variance(v, alpha).mean((2, 3)),
        atol=1e-7,
        rtol=1e-6,
    )
    v.sum().backward()
    for grad in (w.grad, g.grad):
        assert grad.isfinite().all() and (grad.abs() > 0).any()
