import pytest
import torch
from torch import nn

from advpur.common.models.upstream import guided_package
from advpur.common.attacks.pgd import pgd_eot
from advpur.research.agdm.adaptive import Draws, SDEDraws
from advpur.research.agdm.guidance import Policy, conditional_score, schedule, structure
from advpur.research.agdm.reference import aggregate, gaussian, observe, read
from advpur.research.agdm.sampling import DDPM, diffpure
from advpur.research.agdm.trajectory import margin, sensitivities


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalize = nn.Identity()
        m = self.backbone = nn.Module()
        m.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        m.bn1 = m.layer1 = m.layer2 = m.layer3 = m.layer4 = m.maxpool = nn.Identity()
        m.relu = nn.Softplus()
        m.avgpool = nn.AdaptiveAvgPool2d(1)
        m.fc = nn.Linear(4, 3)

    def forward(self, x):
        return read(self, x)[0]


class Noise(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, x, t):
        return self.conv(x)+.001*t[:, None, None, None]


def setup_models():
    torch.manual_seed(61)
    guide = Network().eval().requires_grad_(False)
    net = Noise().eval().requires_grad_(False)
    process = guided_package()[1].create_gaussian_diffusion(steps=1000, learn_sigma=True)
    config = dict(sampling=dict(levels=4, t_gate=2, tau=1, sar_beta=.1),
                  observation=dict(count=4, noise_std=.01))
    x = torch.rand(2, 1, 24, 24)*.6+.2
    return DDPM(net, process, guide, config), x


def test_no_guide_matches_upstream_ddpm_including_terminal_noise_mask():
    sampler, x = setup_models()
    torch.manual_seed(29)
    t = torch.full((len(x),), 3, dtype=torch.long)
    st = sampler.process.q_sample(2*x-1, t)
    for i in reversed(range(4)):
        st = sampler.process.p_sample(sampler.unet, st, t.fill_(i))["sample"]
    actual = sampler.run(x, Policy(scale=0), 29)
    torch.testing.assert_close(actual, ((st+1)/2).clamp(0, 1), atol=0, rtol=0)


@pytest.mark.parametrize("category,feature,sar", [("none", True, "none"), ("current", False, "none"),
                                                   ("reference", True, "both"), ("current", True, "both")])
def test_replay_matches_unrolled_gradient_and_forward(category, feature, sar):
    sampler, x = setup_models()
    x.requires_grad_(True)
    p = Policy(scale=70, late=True, category=category, feature=feature, multi=True, gate="joint", sar=sar)
    kwargs = dict(temperature=dict(entropy=.9, variance=1e-8))
    y = sampler.run(x, p, 184, **kwargs)
    g, = torch.autograd.grad(y.square().sum(), x)
    y2 = sampler.run(x, p, 184, replay=False, **kwargs)
    g2, = torch.autograd.grad(y2.square().sum(), x)
    assert torch.isfinite(g).all() and g.abs().max() > 0
    torch.testing.assert_close(g, g2, rtol=2e-5, atol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(sampler.run(x, p, 184, **kwargs), y2)
    with pytest.raises(ValueError):
        sampler.run(x, p, 184, gate=torch.ones(len(x)))


def test_stability_and_late_schedule():
    sampler, x = setup_models()
    p = Policy(late=True)
    assert schedule(4, p, sampler.plan) < schedule(2, p, sampler.plan) < schedule(1, p, sampler.plan)
    prob = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [0., 1.]]])
    o = aggregate(prob, prob)
    torch.testing.assert_close(o.consistency, torch.tensor([1., 0.]))
    torch.testing.assert_close(o.variance, torch.tensor([0., .5]))
    temp = dict(entropy=1., variance=1.)
    assert o.reliability("joint", temp)[0] == 1
    assert o.reliability("joint", temp)[1] < o.reliability("variance", temp)[1]
    single = observe(sampler.guide, x, sampler.settings["observation"], 26, multi=False)
    torch.testing.assert_close(single.prob, read(sampler.guide, x)[0].softmax(1))


def test_signed_sar_descriptors_ignore_within_cell_permutation():
    _, x = setup_models()
    x = x.double()
    permuted = x.view(2, 1, 6, 4, 6, 4).flip((3, 5)).view_as(x)
    for mode in ("edge", "contrast", "both"):
        torch.testing.assert_close(structure(x, mode), structure(permuted, mode), atol=1e-12, rtol=1e-12)


def test_sign_of_semantic_distance():
    sampler, x = setup_models()
    x = x.double()
    sampler.guide.double()
    target = observe(sampler.guide, x, sampler.settings["observation"], 123)
    state = (2*x-1)*.3
    direction = conditional_score(sampler.guide, state, target.prob, target.feature,
                                  structure(x, "none"), Policy(category="none"), 0., outer=False)
    def distance(z):
        h = read(sampler.guide, (z+1)/2)[1]
        return (1-torch.cosine_similarity(h, target.feature)).sum()
    assert distance(state+direction*100) < distance(state)


def test_full_eot_reproducible_stream_and_fresh_defense_draws():
    sampler, x = setup_models()
    settings = dict(epsilon=8/255, step_size=2/255, steps=2, eot=3, restarts=1, norm="linf")
    policy = Policy(scale=80, gate="joint", multi=True, late=True, sar="both")
    def stream():
        return Draws(sampler, lambda z: read(sampler.guide, z)[0], policy,
                     dict(entropy=.9, variance=1e-7), 861)
    first = stream()
    a = first(x)
    b = first(x)
    assert not torch.equal(a, b)
    torch.testing.assert_close(a, stream()(x))
    active = stream()
    adv = pgd_eot(active, x, torch.tensor([0, 1]), settings)
    assert active.count == 9
    assert adv.isfinite().all() and 0 < (adv-x).abs().max() <= 8/255+1e-6


def test_direct_sde_recomputation_equals_literal_euler_autograd():
    pytest.importorskip("torchsde")
    sampler, x = setup_models()
    cfg = dict(diffusion=dict(model=dict(in_channels=1, image_size=24, learn_sigma=True)),
               purification=dict(sde=dict(gradient="direct"), resize_to_model=False))
    x.requires_grad_(True)
    nominal = diffpure(cfg, sampler.unet, 70)
    actual = SDEDraws(cfg, sampler.unet, nn.Identity(), 91)
    a = nominal(x, noise=gaussian(x.shape, 91, x), brownian_entropy=1000091)
    b = actual.image(x)
    torch.testing.assert_close(a, b)
    ga, = torch.autograd.grad(a.square().sum(), x)
    gb, = torch.autograd.grad(b.square().sum(), x)
    torch.testing.assert_close(ga, gb)
    assert ga.isfinite().all() and ga.norm() > 0


def test_offline_sensitivity_matches_direct_scale_derivative():
    sampler, x = setup_models()
    # Magnify the image readout to avoid testing in the FP32 cancellation regime.
    def reader(v):
        a = v[:, :, :12].sum((1, 2, 3))
        b = v[:, :, 12:].sum((1, 2, 3))
        return torch.stack((a, b, -a), dim=1)
    y = torch.tensor([0, 1])
    temp = dict(entropy=1, variance=1e-6)
    _, trace = sensitivities(sampler, reader, x, y, 481, 714, temp)
    # r multiplies each step. Use its derivative as the exact common scale derivative at zero.
    from advpur.research.agdm.guidance import components
    ref = observe(sampler.guide, x, sampler.settings["observation"], 714)
    scale = x.new_zeros(len(x), requires_grad=True)
    rng = torch.Generator().manual_seed(481)
    def draw():
        return torch.randn(x.shape, generator=rng)
    a, b = sampler.coeff[3, :2]
    state = (a*(2*x-1)+b*draw()).requires_grad_(True)
    for i in reversed(range(4)):
        t = y.new_full((len(y),), i)
        mean, lv, _ = sampler.posterior(state, t)
        c, f, *_ = components(sampler.guide, state, ref.prob, ref.feature, None, Policy())
        g, = torch.autograd.grad((c+f).sum(), state, create_graph=True)
        state = mean+lv.exp()*g*scale[:, None, None, None]+int(i>0)*(.5*lv).exp()*draw()
    value = margin(reader(((state+1)/2).clamp(0, 1)), y).sum()
    direct, = torch.autograd.grad(value, scale)
    torch.testing.assert_close(trace["both_slope"].sum(1), direct, rtol=1e-5, atol=1e-11)
