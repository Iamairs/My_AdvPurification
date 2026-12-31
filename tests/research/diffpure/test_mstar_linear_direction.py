"""Synthetic direction sanity checks independent of the MSTAR tensors."""
import torch
import pytest

from advpur.research.diffpure.mstar_linear.layer_recovery import direction as d


def test_overshoot_and_perfect():
    x = torch.eye(20)
    a = torch.zeros_like(x)
    one = d.paired(x, a, x, x)
    far = d.paired(x, a, 3*x, x)
    assert one["closer"].all() and not far["closer"].any()
    assert (far["cos"] == 1).all() and not one["donor"].any()
    assert torch.equal(one["cos"], far["cos"])


def test_drift_and_identity():
    x = torch.eye(20)
    a = torch.zeros_like(x)
    q = x.roll(1, 0)*3
    out = d.paired(x, a, x+q, x+q)
    assert (out["oracle"]==1).all() and not out["closer"].any()
    assert not d.paired(a, a, x, x)["valid"].any()
    assert not d.paired(x, a, a, x)["valid"].any()
    with pytest.raises(ValueError):
        d.paired(x[:10], a, x, x)


def test_geometry_and_optimum():
    x, a, y = torch.randn(3, 20, 4, 5, generator=torch.Generator().manual_seed(123))
    out = d.paired(x, a, y, x)
    expected = (x-y).flatten(1).norm(dim=1)
    torch.testing.assert_close(out["length"]**2+out["move"]**2
                               -2*out["cos"]*out["length"]*out["move"], expected**2)
    t = out["cos"].clamp_min(0)*out["length"]/out["move"]
    end = (x-a-t[:, None, None]*(y-a)).flatten(1).norm(dim=1)
    torch.testing.assert_close(out["best"], 1-(end/out["length"])**2)
    assert torch.equal(d.local(x,a,y)["closer"], out["closer"])
    torch.testing.assert_close(d.agreement(a,y,y),torch.ones(20))


def test_fixed_step():
    a = torch.full((5,1,8,8), .5)
    b = d.step(a, a+.2)
    torch.testing.assert_close(b, a+1/255)
    torch.testing.assert_close(b, d.step(a, a+.02))
    torch.testing.assert_close(a, d.step(a, a))
