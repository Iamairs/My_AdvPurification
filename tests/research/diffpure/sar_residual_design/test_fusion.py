import pytest
import torch
from torch import nn

from advpur.research.diffpure.sar_residual_design import model as m, objectives as obj
from advpur.research.diffpure.sar_residual_design.statistics import intervals


def images():
    return torch.rand(3, 2, 1, 12, 16, generator=torch.Generator().manual_seed(66))


def test_pixel_example_and_exact_energy_before_overlap():
    b = torch.tensor([3.0, 4.0]).repeat(32).view(1, 64, 1, 1)
    s = torch.tensor([8.0, 6.0]).repeat(32).view_as(b)
    zero, one = torch.tensor(0.0), torch.tensor(1.0)
    torch.testing.assert_close(m.mix_blocks(b, s, zero, one).flatten()[:2], torch.tensor([4.0, 3.0]))
    torch.testing.assert_close(m.mix_blocks(b, s, one, zero).flatten()[:2], torch.tensor([6.0, 8.0]))
    b, s = map(m.windows, images()[:2])
    for a in (0.0, 0.25, 0.5, 1.0):
        for u in (0.0, 0.4, 1.0):
            q = m.mix_blocks(b, s, torch.tensor(a), torch.tensor(u))
            torch.testing.assert_close(m.rms(q), torch.lerp(m.rms(b), m.rms(s), a))


def test_overlap_manual_average_and_endpoints():
    x, b, s = images()
    pair = m.describe(b, s, b - x, s - x)
    gates = torch.rand(2, 2, 2, 3)
    q = m.fuse(pair, gates)
    reference = torch.zeros_like(q)
    count = torch.zeros_like(q)
    for i in range(2):
        for j in range(3):
            sl = (..., slice(4 * i, 4 * i + 8), slice(4 * j, 4 * j + 8))
            br, sr = b[sl], s[sl]
            norm = lambda v: torch.linalg.vector_norm(v, dim=(-2, -1), keepdim=True)
            a, u = gates[:, :, i, j, None, None].chunk(2, dim=1)
            v = torch.lerp(br / norm(br), sr / norm(sr), u)
            reference[sl] += torch.lerp(norm(br), norm(sr), a) * v / norm(v)
            count[sl] += 1
    torch.testing.assert_close(q, (reference / count).clamp(0, 1))
    for mode in m.MODES:
        for k in (0, 1):
            assert torch.equal(m.fuse(pair, torch.full_like(gates, k), mode), pair[k])
    with pytest.raises(ValueError):
        m.windows(b[..., :-1])


@pytest.mark.parametrize("black", ["left", "right", "both"])
def test_empty_patches(black):
    x = torch.zeros(2, 1, 8, 8)
    a = torch.rand_like(x)
    left = (x if black != "right" else a).clone().requires_grad_()
    right = (x if black != "left" else a).clone().requires_grad_()
    q = m.fuse(m.describe(left, right, x, x), torch.full((2, 2, 1, 1), 0.4))
    torch.testing.assert_close(q, torch.lerp(left, right, 0.4))
    for g in torch.autograd.grad(q.sum(), [left, right]):
        assert g.isfinite().all()


@pytest.mark.parametrize("mode", m.MODES)
def test_features_and_readout(mode):
    x, b, s = images()
    x.requires_grad_()
    pair = m.describe(b, s, b - x, s - x)
    assert pair.features.shape == (2, 6, 2, 3)
    f = pair.features[0, :, 0, 0]
    l, h, even, odd = [p[0, :, :8, :8].flatten() for p in (b, s, b - x, s - x)]
    torch.testing.assert_close(f, torch.stack([l.norm() / 8, h.norm() / 8,
        (l @ h) / (l.norm() * h.norm()), even.norm() / 8, odd.norm() / 8, (h - l).norm() / 8]))
    net = m.LocalMixer(torch.zeros(6), torch.ones(6), mode)
    g = net.weights(pair.features)
    if mode in ("pixel", "tied"):
        assert torch.equal(g[:, 0], g[:, 1])
    if mode == "global":
        assert g.shape == (2, 2, 1, 1)
    net(pair).sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert all(p.grad.isfinite().all() for p in net.parameters())


def test_matched_residual_boundaries_and_gradient():
    x = torch.tensor([0.0, 0.3, 0.8, 1.0]).view(1, 1, 2, 2).repeat(10, 1, 1, 1)
    q = torch.full_like(x, 0.25, requires_grad=True)
    c, frac = obj.controls(x, q, torch.Generator().manual_seed(7))
    assert not c.requires_grad
    torch.testing.assert_close((c - x).abs(), (q - x).abs().expand_as(c))
    assert torch.equal(c[..., 0, 0], q[..., 0, 0].expand(2, -1, -1))
    assert not torch.equal(c[0], c[1])
    torch.testing.assert_close(frac, torch.full_like(frac, 0.05**2 / (0.25**2 + 0.05**2 + 0.55**2 + 0.75**2)))
    own = torch.tensor([10.0, 10.0, 10.0], requires_grad=True)
    target = obj.threshold(own, torch.tensor([[-3.0, 4.0, 18.0], [-5.0, 8.0, 16.0]]))
    assert not target.requires_grad
    torch.testing.assert_close(target, torch.tensor([1.0, 6.0, 10.0]))


def test_loss_masks_already_wrong_without_cutting_input_gradient():
    r = nn.Sequential(nn.Flatten(), nn.Linear(4, 2, bias=False)).requires_grad_(False)
    r[1].weight.copy_(torch.tensor([[1.0] * 4, [-1.0] * 4]))
    x = torch.full((2, 1, 2, 2), 0.5)
    q = torch.full_like(x, 0.1, requires_grad=True)
    labels = torch.tensor([0, 1])
    m0 = torch.tensor(4.0)
    clean = obj.margin(r(x), labels)
    costs, grads = {}, {}
    for kind in ("reconstruction", "fixed", "dynamic", "ce"):
        cost, _ = obj.loss(r, q, x, labels, clean, m0, kind, 3.0, torch.Generator().manual_seed(12), 1.0)
        costs[kind] = cost.item()
        grads[kind] = torch.autograd.grad(cost, q)[0]
        torch.testing.assert_close(grads[kind][1], grads["reconstruction"][1])
    assert costs["fixed"] - costs["reconstruction"] == pytest.approx(1.2, abs=1e-4)
    assert grads["fixed"][0].mean() < grads["reconstruction"][0].mean()
    assert all(p.grad is None for p in r.parameters())


def test_paired_interval_conditions_on_class_counts():
    values = [[-1, 1], [-1, 1], [5, 4]]
    assert intervals(values, [0, 0, 1], 6, draws=100).tolist() == [[1, 2], [1, 2]]
