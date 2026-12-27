"""Synthetic regression tests. No robustness measurements are inferred from them."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from advpur.research.diffpure.trajectory_bridge import path, semantic
from advpur.research.sar_structure.bridge import bridge_noise


def schedule(level=120):
    a = np.cumprod(1-np.linspace(1e-4, .02, 1000))
    p = SimpleNamespace(model_mean_type=SimpleNamespace(name="EPSILON"), rescale_timesteps=False,
                        timestep_map=list(range(1000)), num_timesteps=1000, alphas_cumprod=a,
                        sqrt_recip_alphas_cumprod=1/np.sqrt(a), sqrt_recipm1_alphas_cumprod=np.sqrt(1/a-1))
    return p, path.Schedule(p, level)


def pairs():
    gen = torch.Generator().manual_seed(778)
    x, d, g = torch.randn(3, 8, 1, 6, 6, dtype=torch.double, generator=gen)
    x = x.sigmoid()
    return x, (x+d*.02).clamp(0, 1), g


@pytest.mark.parametrize("level", [20, 40, 120])
def test_forward_matches_adbm_and_recovers_clean(level):
    x, obs, noise = pairs()
    process, board = schedule(level)
    for k in range(20):
        z, target = path.forward_pair(board, x, obs, noise, k)
        expected = bridge_noise(process, 2*x-1, 2*obs-1, noise, path.clock(z, board.grid[k]), level-1)
        torch.testing.assert_close(target, expected, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(path.to_clean_target(board, x, z, k), target, atol=1e-11, rtol=1e-11)
        if k == 0:
            torch.testing.assert_close(z, board.start(obs, noise))
        direct, eps = path.forward_pair(board, x, obs, noise, k, direct=True)
        a, b = board.ab[board.grid[k]]
        torch.testing.assert_close(direct, a*(2*obs-1)+b*noise)
        torch.testing.assert_close((direct-b*eps)/a, x*2-1)


def test_rollout_uses_own_predictions_and_no_target_in_prefix():
    x, obs, field = pairs()
    _, board = schedule()
    history = []

    def pred(z, t):
        history.append((z.clone(), t.clone()))
        return z*.4

    k = 17
    state, t, target = path.training_pair(pred, board, "roll75", x, obs, field, k, True)
    assert len(history) == k and int(t[0]) == board.grid[k]
    expected = board.start(torch.cat((obs[:6], x[6:])), field)
    for j, (z, u) in enumerate(history):
        torch.testing.assert_close(expected, z)
        expected = board.advance(z, z*.4, j)[0]
    torch.testing.assert_close(expected, state)
    a, b = board.ab[board.grid[k]]
    torch.testing.assert_close((state-b*target)/a, 2*x-1)
    different = x.clone()
    different[:6] = 1-different[:6]
    state2, _, target2 = path.training_pair(pred, board, "roll75", different, obs, field, k, True)
    torch.testing.assert_close(state, state2)
    assert not torch.equal(target, target2)
    normal = path.training_pair(pred, board, "bridge75", x, obs, field, k, True)
    assert not torch.equal(normal[0], state)
    torch.testing.assert_close(normal, path.training_pair(pred, board, "roll75", x, obs, field, k, False))


def test_balanced_rollout_draws_and_identity_slots():
    x, obs, field = pairs()
    a, b, use = path.grid_draws(2334, 4000, 8, 28172)
    assert a.shape == (4000, 8) and int(a.min()) == 0 and int(a.max()) == 2333
    for flags in (use, ~use):
        assert torch.bincount(b[flags]).tolist() == [100]*20
    assert b[use].sum() == 19000
    for group in path.GROUPS:
        image = path.observations(x, obs, group)
        n = 8 if group == "clean" else 2 if group.endswith("75") else 0
        assert int((image == x).flatten(1).all(1).sum()) == n
    with pytest.raises(ValueError):
        path.grid_draws(10, 41, 8, 1)
    with pytest.raises(ValueError):
        path.observations(x, obs, "combined")


def test_calibration_partition_and_quantile():
    ids = [f"val/{i}" for i in range(50)]
    labels = [i % 5 for i in range(50)]
    calibration, rest = semantic.calibration_indices(ids, labels, 4)
    assert len(calibration) == 20 and len(rest) == 30 and not set(calibration) & set(rest)
    reversed_ids, _ = semantic.calibration_indices(ids[::-1], labels[::-1], 4)
    assert {ids[i] for i in calibration} == {ids[::-1][i] for i in reversed_ids}
    with pytest.raises(ValueError):
        semantic.calibration_indices(["test/a", "val/b"], [0, 0], 1)
    x = torch.tensor([[[1., -1.], [2., -2.]], [[3., -3.], [6., -6.]]])
    ref = torch.zeros(2, 2)
    expected = torch.tensor([[2., 2.], [4., 4.]])
    torch.testing.assert_close(semantic.calibrate(x+2, ref-1, .5), expected)
    assert torch.count_nonzero(semantic.calibrate(x, ref, 0)) == 0
    torch.testing.assert_close(semantic.penalty(x[:, 0], ref, expected[0]), torch.tensor([0., 2.]))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.fc = nn.Linear(36, 4, bias=False)

    def forward(self, image):
        return self.backbone.fc(image.flatten(1))


@pytest.mark.parametrize("mode", ["semantic", "late"])
def test_query_and_reference_gradients_through_twenty_steps(mode):
    torch.manual_seed(101)
    p, board = schedule(40)
    net = Tiny().double().requires_grad_(False)
    x, _, field = pairs()
    x = (.4*x+.3).requires_grad_()
    v = torch.randn(len(x), 36, dtype=x.dtype, requires_grad=True)
    model = SimpleNamespace(purifier=SimpleNamespace(noise_model=lambda z, t: z*.5, process=p),
                            classifier=net, observe=lambda a, n: (a, v))
    tau = torch.full((20, 4), .015, dtype=x.dtype)
    purify = semantic.TrajectoryBridge(model, 40, mode, tau)
    result = purify(x, field, field)
    gx, gv = torch.autograd.grad(result.square().sum(), (x, v))
    assert all(t.isfinite().all() and t.norm() > 0 for t in (gx, gv))
    with torch.no_grad():
        torch.testing.assert_close(result, purify(x, -field, field))
        dx, dv = torch.randn_like(x), torch.randn_like(v)
        def value(scale):
            model.observe = lambda a, n: (a, v+scale*dv)
            return purify(x+scale*dx, field, field).square().sum()
        torch.testing.assert_close((value(1e-6)-value(-1e-6))/2e-6,
                                   (gx*dx).sum()+(gv*dv).sum(), atol=2e-6, rtol=1e-5)


def test_in_band_exact_identity_and_step_limit():
    torch.manual_seed(135)
    net = Tiny().double().requires_grad_(False)
    x, obs, _ = pairs()
    ref = net(obs)
    with torch.no_grad():
        y = semantic.steer(net, x, ref, x.new_full((4,), 10.))
        torch.testing.assert_close(y, x, atol=0, rtol=0)
        z = semantic.steer(net, x, ref, x.new_zeros(4), steps=1)
        assert 0 < (z-x).abs().max() <= .6/255+1e-10
        assert semantic.penalty(net(z), ref, x.new_zeros(4)).sum() < semantic.penalty(net(x), ref, x.new_zeros(4)).sum()
    with pytest.raises(ValueError):
        semantic.steer(net, x, ref, x.new_zeros(1))
