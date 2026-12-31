import numpy as np
import torch

from advpur.research.agdm.fixed import auxiliary_columns
from advpur.research.agdm.reference import aggregate
from advpur.research.agdm.report import bootstrap_indices, difference, paired


def test_gate_columns_do_not_require_labels():
    p = torch.tensor([[[.8, .2], [.4, .6]], [[.7, .3], [.6, .4]]])
    o = aggregate(p, p)
    t = dict(entropy=.3, variance=.01)
    rows = auxiliary_columns(o, o, t)
    assert rows["multi"] == [0, 0]
    assert o.reliability("maxp", t).tolist() == rows["multi_confidence"]
    torch.testing.assert_close(torch.tensor(rows["gate_joint"]),
                               torch.tensor(rows["gate_variance"])*torch.tensor(rows["gate_entropy"]))


def test_paired_diagnostics_exclude_unrelated_flips():
    y = np.arange(20)%10
    pred, anchor, ref = (y.copy() for _ in range(3))
    pred[[1, 5, 8]] = [4, 6, 0]
    ref[[1, 4, 5, 8]] = [4, 0, 3, 1]
    anchor[[3, 4, 8]] = [1, 1, 1]
    point = paired(y, pred, anchor, ref)
    assert point["flipped"] == 5 and point["corrected"] == point["damaged"] == 2
    assert point["followed_wrong"] == 1 and point["damaged_wrong"] == 2
    assert point["corrected_wrong"] == point["corrected_right"] == 1
    assert point["wrong_ref_at_risk"] == 2 and point["delta_pp"] == 0
    assert np.all(bootstrap_indices(20)%10 == y)
    assert difference(np.zeros(20)) == dict(lo95=0., hi95=0., delta_pp=0.)
