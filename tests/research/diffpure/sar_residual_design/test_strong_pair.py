import torch

from advpur.research.diffpure.sar_residual_design import strong_pair as sp
from tests.research.diffpure.sar_residual_design.test_comparison import FakeSampler


def decision_rows():
    results = []
    for group in ("screen100", "rest313"):
        for spec in sp.modes():
            mode, a, u = spec
            results.append(dict(method=sp.name(spec), group=group, mode=mode,
                                rmse=1 + a + 2 * u, correct=100, passed=int(a == 1 or u == .5)))
    return results


def test_validation_only_gate_does_not_reselect_on_second_part():
    rows = decision_rows()
    plan = sp.decide(rows)
    assert len(sp.modes()) == 30 and plan["proceed"]
    assert "dual_0.5_0.5" in plan["locked"] and "pixel_0.5_0.5" in plan["locked"]
    for r in rows:
        if r["group"] == "rest313":
            r["rmse"] = 100 - r["rmse"]
            r["passed"] = int(r["method"].endswith("_1_1"))
    new = sp.decide(rows)
    assert not new["proceed"]
    assert new["winners"] == plan["winners"]


def test_42_evaluations_and_differentiable_control():
    sampler = FakeSampler()
    a = torch.rand(1, 1, 16, 16, requires_grad=True)
    z = torch.randn_like(a)
    q = sp.purify(sampler, a, z, ("dual", .5, .75))
    assert len(sampler.calls) == 42
    grad, = torch.autograd.grad(q.sum(), a)
    assert grad.isfinite().all() and grad.abs().sum() > 0
