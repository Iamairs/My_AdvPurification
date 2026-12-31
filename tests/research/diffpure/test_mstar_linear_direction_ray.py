import torch

from advpur.research.diffpure.mstar_linear.layer_recovery.direction_ray import feasible


def test_open_intervals():
    # The third class overtakes the first competitor before, exactly at or after the true crossing.
    initial = torch.tensor([[0., 1., -3.]]*5)
    final = torch.tensor([[0., .5, -3.], [0., 2., -4.], [0., -2., 2.], [0., 1., -2.], [0., 0., 0.]])
    ok, less, more = feasible(initial,final,torch.zeros(5,dtype=torch.long))
    assert ok.tolist()==[True,False,True,False,False]
    assert less.tolist()==[False,False,True,False,False]
    assert more.tolist()==[True,False,False,False,False]
