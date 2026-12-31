import torch

from advpur.research.diffpure.cifar10_readout.displacement import offset, vectors, ray


def test_direction_and_distance_are_distinct():
    x = torch.eye(20)
    a = torch.zeros_like(x)
    good = vectors(x,a,x)
    too_far = vectors(x,a,3*x)
    assert good["closer"].all() and not too_far["closer"].any()
    assert not good["donor"].any() and (too_far["cosine"]==1).all()
    assert not vectors(x,x,a)["valid"].any()


def test_rgb_rms_and_clipping():
    a = torch.full((3,3,32,32),.5)
    v = torch.randn(a.shape,generator=torch.Generator().manual_seed(7))
    step = offset(a,v)
    torch.testing.assert_close((step-a).square().mean((1,2,3)).sqrt(),torch.full((3,),3/255))
    torch.testing.assert_close(step,offset(a,2*v))
    torch.testing.assert_close(a,offset(a,0*v))
    assert (offset(2*a,a)==1).all()


def test_feasible_logit_ray():
    start = torch.tensor([[0.,1.,-3.]]*4)
    end = torch.tensor([[0.,.5,-3.],[0.,-2.,2.],[0.,2.,-4.],[0.,0.,0.]])
    less,more = ray(start,end,torch.zeros(4,dtype=torch.long))
    assert less.tolist()==[False,True,False,False]
    assert more.tolist()==[True,False,False,False]
