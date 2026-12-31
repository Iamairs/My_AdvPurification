import pytest
import torch

from advpur.research.diffpure.paired_displacement import model as m


def test_response_in_affine_mixture():
    z = torch.randn(4,3,16,16,generator=torch.Generator().manual_seed(7))
    a = torch.full_like(z,.2)
    truth = torch.full_like(z,.6)
    g = torch.tensor([.1,.2,.3,.4]).view(-1,1,1,1)
    p,n = [(1-g)*truth+g*(a+sign*.2*z) for sign in (1,-1)]
    estimate = m.response(p,n,z,.2)
    torch.testing.assert_close(estimate,g)
    torch.testing.assert_close(a+((p+n)/2-a)/(1-estimate),truth)
    torch.testing.assert_close(m.response(n,p,z,.2),torch.zeros_like(g))
    torch.testing.assert_close(m.response(p,n,z,.001),torch.full_like(g,.5))


@pytest.mark.parametrize("channels",[1,3])
def test_pair_symmetry_batch_independence_and_gradients(channels):
    rng = torch.Generator().manual_seed(7)
    a = torch.rand(3,channels,16,16,generator=rng,requires_grad=True)
    z = torch.randn(a.shape,generator=rng)
    p,n = [.7*a+.05*s*z for s in (1,-1)]
    output = m.combine(a,p,n,z,.25)
    torch.testing.assert_close(output,m.combine(a,n,p,-z,.25))
    torch.testing.assert_close(output[:1],m.combine(a[:1],p[:1],n[:1],z[:1],.25))
    assert 0<=output.min() and output.max()<=1
    grad, = torch.autograd.grad(output.square().mean(),a)
    assert torch.isfinite(grad).all() and grad.norm()>0


def test_flat_field_and_window():
    a = torch.full((2,1,12,12),.375)
    torch.testing.assert_close(m.combine(a,a,a,0*a,.1),a)
    with pytest.raises(ValueError):
        m.local_stats(a,4)
