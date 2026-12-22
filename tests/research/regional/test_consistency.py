import torch

from advpur.research.regional.consistency import (
    CANDIDATES,
    ConsistencyGate,
    feature_blocks,
    features_for,
    fit,
    response,
    transformed,
)


def test_budget_and_input_gradient_for_each_gate():
    torch.manual_seed(777)
    x = torch.rand(30, 1, 8, 8, requires_grad=True)

    def texture(v):
        return (10 * v.mean((-2, -1), keepdim=True) - 5, None)

    a = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64, 10))
    b = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64, 10))
    detail, moved = transformed(x)
    features = feature_blocks(
        texture(x)[0],
        a(x),
        b(x),
        *[torch.stack([a(u) for u in v]) for v in (detail, moved)],
    )
    clean = torch.arange(len(x)) < 12
    for name in CANDIDATES:
        matrix = features_for(features, name).detach()
        y = torch.arange(len(x)) % 3 == 0
        result = fit(matrix, y, clean)
        gate = ConsistencyGate(name, result)
        p = gate(x, texture, a, b)
        other = response(matrix, **result)[0]
        torch.testing.assert_close(p.flatten(), other)
        prior = texture(x)[0].sigmoid()
        assert (p >= prior).all() and (p <= 1).all()
        assert abs(float((p - prior)[clean].mean().detach()) - 0.04) < 1e-6
        grad = torch.autograd.grad(p.sum(), x)[0]
        assert grad.isfinite().all() and grad.abs().sum() > 0
