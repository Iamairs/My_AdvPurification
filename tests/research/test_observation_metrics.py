import torch

from advpur.research.sar_structure.observation_study import relation_stats


def test_near_zero_certified_bound_does_not_create_negative_same_sign_count():
    # A tiny positive bound can be crossed in sign while remaining inside the
    # explicit 1e-6 tolerance used for interval violations. These are distinct events.
    observed = torch.tensor([[[[.6, .4], [.6, .4]]]], dtype=torch.float64)
    predicted = torch.full_like(observed, .5)
    stats = relation_stats(predicted, observed, epsilon=.1-1e-8)
    assert stats[0, 0] == 1
    assert stats[0, 1] == 1
    assert stats[0, 2] == 0
    assert stats[0, 3] == 0
