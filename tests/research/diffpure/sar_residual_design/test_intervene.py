import numpy as np
import torch

from advpur.research.diffpure.sar_residual_design import intervene, model


def test_pure_interventions_and_uniform_displacement():
    x, b, s = torch.rand(3, 3, 1, 16, 20, generator=torch.Generator().manual_seed(888))
    pair = model.describe(b, s, b - x, s - x)
    w = torch.rand(3, 2, 3, 4)
    results, fraction = intervene.variants(pair, w)
    assert torch.equal(results["S"], s)
    for key, i in (("amplitude", 0), ("layout", 1)):
        temp = w.clone()
        temp[:, 1 - i].fill_(1)
        torch.testing.assert_close(results[key], model.fuse(pair, temp))
    norm = lambda v: (v - s).flatten(1).norm(dim=1)
    torch.testing.assert_close(norm(results["uniform"]), torch.minimum(norm(results["Q"]), norm(b)))
    assert torch.isfinite(fraction).all()


def test_two_order_decomposition_including_interactions():
    s = np.array([1.0, 1.0, 0.0, 0.0])
    a = np.array([1.0, 0.0, 1.0, 0.0])
    u = np.array([0.0, 0.0, 1.0, 0.0])
    q = np.array([0.0, 0.0, 1.0, 1.0])
    amp, layout = intervene.contributions(s, a, u, q)
    np.testing.assert_allclose(amp, [0, -0.5, 0.5, 0.5])
    np.testing.assert_allclose(layout, [-1, -0.5, 0.5, 0.5])
    np.testing.assert_allclose(amp + layout, q - s)
