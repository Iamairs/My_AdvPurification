"""Protocol and differentiability checks. No learned result is inferred from these tests."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from advpur.research.diffpure.semantic_reverse.paired_path import Schedule, paired_targets
from advpur.research.diffpure.semantic_reverse.paired_model import PairedNoise, purify
from advpur.common.models.upstream import guided_package


def process():
    a = np.cumprod(1-np.linspace(1e-4, .02, 1000))
    return SimpleNamespace(model_mean_type=SimpleNamespace(name="EPSILON"), rescale_timesteps=False,
                           timestep_map=list(range(1000)), num_timesteps=1000, alphas_cumprod=a,
                           sqrt_recip_alphas_cumprod=1/np.sqrt(a), sqrt_recipm1_alphas_cumprod=np.sqrt(1/a-1))


@pytest.mark.parametrize("mode", ["B", "C", "D", "E"])
def test_all_paired_controls_recover_the_intended_image(mode):
    rng = torch.Generator().manual_seed(27271)
    draw = lambda: torch.randn(4, 1, 7, 7, generator=rng, dtype=torch.double)
    schedule = Schedule(process())
    clean = draw().sigmoid()
    observed = (clean+.02*draw()).clamp(0, 1)
    gaussian, eps, eps2, state2 = (draw() for _ in range(4))
    a, b = torch.tensor([schedule.ab[i] for i in [19, 13, 6, 0]], dtype=torch.double).T[:, :, None, None, None]
    state = a*(2*clean-1)+b*gaussian
    z, target = paired_targets(mode, clean, observed, a, b, schedule.sigma, (state, eps),
                               gaussian=gaussian, alternative=(state2, eps2))
    torch.testing.assert_close(z[0], (a*(2*observed-1)+b*gaussian)[0])
    truth = {"B": state-b*eps, "C": state-b*eps, "D": a*(2*clean-1), "E": state2-b*eps2}
    torch.testing.assert_close((z-b*target)/a, truth[mode]/a)
    if mode in ("B", "C"):
        z, v = paired_targets(mode, clean, clean, a, b, schedule.sigma, (state, eps))
        torch.testing.assert_close(z, state, rtol=0, atol=0)
        torch.testing.assert_close(v, eps, rtol=0, atol=0)


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv = nn.Conv2d(n, 2, 1)
        self.time = nn.Linear(8, 2)

    def forward(self, x, e):
        return torch.tanh(self.conv(x)+self.time(e)[:, :, None, None])


class TinyNet(nn.Module):
    model_channels, num_classes, in_channels, out_channels, dtype = 2, None, 1, 2, torch.float32

    def __init__(self):
        super().__init__()
        self.time_embed = nn.Linear(2, 8)
        self.input_blocks = nn.ModuleList([Block(1)])
        self.middle_block = Block(2)
        self.output_blocks = nn.ModuleList([Block(4)])
        self.out = nn.Conv2d(2, 2, 1)

    def forward(self, x, t):
        e = self.time_embed(guided_package()[0].timestep_embedding(t, 2))
        u = self.input_blocks[0](x, e)
        h = self.middle_block(u, e)
        return self.out(self.output_blocks[0](torch.cat((h, u), 1), e))


def test_low_rank_changes_have_gradients_and_do_not_mutate_observer():
    torch.manual_seed(710)
    net = TinyNet()
    model = PairedNoise(net, torch.randn(5), 2)
    x, t, v = torch.rand(3, 1, 5, 5), torch.tensor([0, 7, 19]), torch.randn(3, 5)
    before = net(x, t).clone()
    out = model(x, t, model.condition(v))
    torch.testing.assert_close(out, before[:, :1], rtol=0, atol=0)
    out.square().sum().backward()
    assert model.adapters["projection"].weight.grad.norm() > 0
    assert model.adapters["decoder"][0].updates[0].up.grad.norm() > 0
    assert all(p.grad is None for p in net.parameters())
    torch.optim.SGD(model.adapters.parameters(), lr=.01).step()
    assert (model(x, t, model.condition(v))-out).abs().max() > 0
    torch.testing.assert_close(before, net(x, t), atol=0, rtol=0)
    assert sum(z.abs().sum() > 0 for z in model.hints(v, "first")) == 1
    assert sum(z.abs().sum() > 0 for z in model.hints(v, "all")) == 20
    assert torch.equal(model.hints(v, "constant")[0], model.hints(v.flip(0), "constant")[0])


def test_gradients_through_full_paired_path_and_anti_symmetry():
    torch.manual_seed(711)
    model = PairedNoise(TinyNet(), torch.randn(5), 2)
    with torch.no_grad():
        model.adapters["projection"].weight.normal_(std=.1)
    model.requires_grad_(False)
    x = (.2+.6*torch.rand(2, 1, 4, 4)).requires_grad_()
    v = torch.rand(2, 5, requires_grad=True)
    field = torch.randn_like(x)
    prior = SimpleNamespace(model=model.backbone, process=process())
    observer = SimpleNamespace(purifier=prior, observe=lambda img, noise: (img, v))
    z = purify(observer, model, x, field, -field)
    g, h = torch.autograd.grad(z.square().sum(), (x, v))
    assert all(torch.isfinite(q).all() and q.norm() > 0 for q in (g, h))
    with torch.no_grad():
        z1 = purify(observer, model, x, -field, field)
        torch.testing.assert_close(z, z1, atol=0, rtol=0)
        dx, dv = torch.randn_like(x), torch.randn_like(v)
        q = .001
        def value(sign):
            observer.observe = lambda img, noise: (img, v+sign*q*dv)
            return purify(observer, model, x+sign*q*dx, field, -field).square().sum()
        torch.testing.assert_close((value(1)-value(-1))/(2*q), (g*dx).sum()+(h*dv).sum(), atol=.002, rtol=.01)


def test_refuse_misaligned_inputs():
    obs, clean = torch.rand(2, 3, 1, 5, 5)
    a, b = torch.ones(3, 1, 1, 1), torch.ones(3, 1, 1, 1)
    for mode in ("D", "E", "invalid"):
        with pytest.raises(ValueError):
            paired_targets(mode, clean, obs, a, b, 1, (clean, obs))
    with pytest.raises(ValueError):
        paired_targets("C", clean, obs, a[:1], b, 1, (clean, obs))
