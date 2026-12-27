"""Local conditional effects, the complete DDIM path and its input derivatives."""
import pytest
import torch
from torch.nn import functional as F

from advpur.common.models.diffusion import DiffusionPurifier
from advpur.research.diffpure.semantic_reverse import conditional as op
from .test_shared_restore import CountingProcess, Noise


def make_purifier(level=180):
    return DiffusionPurifier(Noise(), CountingProcess(), {},
                             dict(noise_steps=level, sampling_steps=20, sampler="ddim", gradient_checkpointing=False))


@pytest.mark.parametrize("level", [20, 180])
def test_unmodified_grid_matches_shared_ddim(level):
    pur = make_purifier(level)
    x = torch.linspace(.25, .75, 35, dtype=torch.double).reshape(1, 1, 5, 7)
    noise = .2*torch.sin(x)
    ticks = []

    def record(k, index, features):
        ticks.append((k, index))
        return torch.zeros_like(features[:, 1:])

    actual = op.reverse(pur, x, noise, level, adjust=record)
    assert ticks == list(enumerate(op.times(level)))
    assert pur.model.calls == op.times(level)
    state = pur.process.q_sample(2*x-1, torch.tensor([level-1]), noise)
    target = ((pur._reverse(state)+1)*.5).clamp(0, 1)
    torch.testing.assert_close(actual, target, atol=0, rtol=0)


def test_correct_units_and_gradients_through_both_observations():
    pur = make_purifier()
    x = torch.linspace(.4, .6, 12, dtype=torch.double).reshape(1, 1, 3, 4).requires_grad_()
    noise = torch.full_like(x, .12)
    out = op.reverse(pur, x, noise, adjust=lambda k, i, f: (.02 if k == 19 else 0)*torch.ones_like(f[:, 1:]))
    torch.testing.assert_close(out, op.reverse(pur, x, noise)+.02)
    w = torch.linspace(-.003, .003, 28, dtype=torch.double)

    def evaluate(image):
        observation = op.blur(image)
        return op.reverse(pur, image, noise, adjust=lambda k, i, f: op.increment(f, observation, w))

    assert torch.autograd.gradcheck(evaluate, (x,), fast_mode=True)


def test_local_effect_subtracts_the_same_state_regression():
    gen = torch.Generator().manual_seed(9201)
    x = torch.randn(4, 4, 9, 8, generator=gen, dtype=torch.double)
    y = .2*op.blur(x[:, 1:2])-.8*x[:, 3:]+.1*x[:, :1]+.5
    gram = op.moment_matrix(x, y)
    chunks = sum(op.moment_matrix(a, b) for a, b in zip(x.chunk(2), y.chunk(2)))
    torch.testing.assert_close(gram, chunks)
    w = op.solve_increment(gram, 3, penalty=0)
    effect = op.increment(x[:, :2], x[:, 3:], w.double())
    # Independent least-squares baseline with a free intercept.
    cols = F.unfold(F.pad(x[:, :2], (1,)*4, mode="reflect"), 3).transpose(1, 2).reshape(-1, 18)
    design = torch.cat((torch.ones_like(cols[:, :1]), cols), 1)
    fit = torch.linalg.lstsq(design, y.flatten()).solution
    truth = y-(design@fit).view_as(y)
    torch.testing.assert_close(effect, truth, atol=2e-7, rtol=2e-7)
    already_known = op.moment_matrix(x, y+.8*x[:, 3:])
    zero = op.solve_increment(already_known, 3, penalty=0)
    assert zero.abs().max().item() < 1e-8


def test_reject_incomplete_or_unregistered_observations():
    x = torch.rand(1, 1, 6, 8)
    with pytest.raises(ValueError):
        op.times(19)
    with pytest.raises(ValueError):
        op.reverse(make_purifier(), x, torch.rand(1, 1, 8, 6))
    with pytest.raises(ValueError):
        op.increment(x.repeat(1, 2, 1, 1), x[..., 1:], torch.zeros(28))
    with pytest.raises(ValueError):
        op.solve_increment(torch.eye(29), 3)
    with pytest.raises(ValueError):
        op.solve_increment(torch.zeros(29, 29), 2)


def test_pathway_split_and_class_sampling():
    from advpur.research.diffpure.semantic_reverse import decompose as dec
    y = torch.tensor([1, 0, 0, 2, 1, 2, 0, 0])
    idx = dec.sample_classes(y, 2, 7)
    assert len(set(idx.tolist())) == 6 and y[idx].bincount().tolist() == [2, 2, 2]
    base = torch.arange(20).reshape(2, 1, 2, 5).double()
    delta = (base+1)*.001
    out = dec.pathway_effects(dict(cc=base, pc=base+delta, cp=base-2*delta, pp=base+3*delta), delta)
    for k, expected in (("start", 3.), ("observation", 0.), ("total", 3.), ("interaction", 4.), ("energy_ratio", 3.)):
        torch.testing.assert_close(out[k], torch.full((2,), expected, dtype=torch.double))
    with pytest.raises(ValueError):
        dec.sample_classes(y, 3, 7)
    with pytest.raises(ValueError):
        dec.pathway_effects(dict(cc=base, pc=base, cp=base, pp=delta), torch.zeros_like(delta))


def test_texture_controls_keep_the_intended_statistics():
    from advpur.research.diffpure.semantic_reverse import texture as tx
    gen = torch.Generator().manual_seed(727)
    a, b = torch.rand(2, 4, 1, 16, 16, dtype=torch.double, generator=gen)
    m, d = (a+b)/2, (a-b)/2
    basis = tx.basis(m)
    signs = torch.where(torch.randn(a.shape, generator=gen) > 0, 1., -1.)
    z = tx.variants(a, m, signs, basis)
    torch.testing.assert_close(z["second"], b)
    torch.testing.assert_close(z["sign"], torch.where(signs > 0, a, b))
    torch.testing.assert_close((z["roll"]-m).square().sum(), d.square().sum())
    torch.testing.assert_close(z["low"]+z["high"]-2*m, d)
    torch.testing.assert_close(((z["low"]-m)*(z["high"]-m)).sum(), a.new_zeros(()), atol=1e-10, rtol=0)
    torch.testing.assert_close(z["scale"].var((-1, -2)), .5*(a.var((-1, -2))+b.var((-1, -2))))


def test_power_preservation_is_before_display_clipping():
    from advpur.research.diffpure.semantic_reverse import power
    gen = torch.Generator().manual_seed(728)
    a, b, x = torch.rand(3, 5, 1, 16, 16, dtype=torch.double, generator=gen)
    m = (a+b)/2
    variants = power.controls(a, m, x)
    fft = lambda v: torch.fft.fft2(v, norm="ortho")
    target = .5*(fft(a).abs().square()+fft(b).abs().square())
    for name in ("rms_mean", "rms_raw"):
        torch.testing.assert_close(fft(variants[name]).abs().square(), target)
    torch.testing.assert_close(fft(variants["raw_mean"]).abs(), fft(x).abs())
    torch.testing.assert_close(fft(variants["mean_raw"]).abs(), fft(m).abs())
    assert torch.all((fft(variants["rms_mean"])*fft(m).conj()).real >= 0)
    assert torch.isfinite(power.controls(a, torch.zeros_like(a), x)["rms_mean"]).all()
    with pytest.raises(ValueError):
        power.controls(a[..., 1:], m[..., 1:], x[..., 1:])


@pytest.mark.parametrize("preserve", [True, False])
def test_shared_clean_prediction_has_known_state_difference_and_two_gradients(preserve):
    from advpur.research.diffpure.semantic_reverse import coupled
    from math import sqrt

    class ConsistentProcess(CountingProcess):
        def q_sample(self, x, t, noise):
            a = self.alphas_cumprod[t[0].item()]
            return sqrt(a)*x+sqrt(1-a)*noise

    pur = DiffusionPurifier(Noise(), ConsistentProcess(), {},
                            dict(noise_steps=180, sampling_steps=20, sampler="ddim", gradient_checkpointing=False))
    gen = torch.Generator().manual_seed(272)
    x = (.3+.4*torch.rand(1, 1, 4, 6, dtype=torch.double, generator=gen)).requires_grad_()
    e = .02*torch.randn(x.shape, dtype=torch.double, generator=gen)
    steps = []

    def observe(k, i, a, b, pos, neg, z):
        steps.append(i)
        torch.testing.assert_close(a-b, 2*sqrt(1-pur.process.alphas_cumprod[i])*e, rtol=0, atol=1e-12)

    out = coupled.reverse(pur, x, e, preserve, observe)
    assert steps == op.times(180) and len(pur.model.calls) == 40
    torch.testing.assert_close(out, coupled.reverse(pur, x, -e, preserve))
    assert torch.autograd.gradcheck(lambda z: coupled.reverse(pur, z, e, preserve), (x,), fast_mode=True)
    no_noise = torch.zeros_like(e)
    torch.testing.assert_close(coupled.reverse(pur, x, no_noise, preserve), op.reverse(pur, x, no_noise))


@pytest.mark.parametrize("level", [20, 180])
def test_same_noise_target_identity_is_algebra_not_model_performance(level):
    """With a perfect paired prediction, DDIM contracts the input difference by b_s/b_t."""
    dtype = torch.float64
    rng = torch.Generator().manual_seed(2720)
    cumulative = (1-torch.linspace(1e-4, .02, 1000, dtype=dtype)).cumprod(0)
    alpha = torch.cat((torch.ones(1, dtype=dtype), cumulative))
    a, b = alpha.sqrt(), (1-alpha).sqrt()
    sigma = b[level]/a[level]
    clean = torch.rand(3, 1, 21, 21, generator=rng, dtype=dtype)*2-1
    change = (torch.rand(clean.shape, generator=rng, dtype=dtype)*2-1)*16/255
    obs = (clean+change).clamp(-1, 1)
    delta = obs-clean
    field = torch.randn(clean.shape, generator=rng, dtype=dtype)
    times = [k+1 for k in op.times(level)]+[0]
    for e in (field, -field):
        z, w = a[level]*clean+b[level]*e, a[level]*obs+b[level]*e
        for t, s in zip(times[:-1], times[1:]):
            noise = torch.randn(z.shape, generator=rng, dtype=dtype)
            paired = noise+delta/sigma
            d1 = ((z-b[t]*noise)/a[t]).clamp(-1, 1)
            d2 = ((w-b[t]*paired)/a[t]).clamp(-1, 1)
            torch.testing.assert_close(d1, d2, rtol=0, atol=1e-12)
            z = a[s]*d1+b[s]*(z-a[t]*d1)/b[t]
            w = a[s]*d2+b[s]*(w-a[t]*d2)/b[t]
            torch.testing.assert_close(w-z, b[s]*delta/sigma, rtol=0, atol=1e-12)
        torch.testing.assert_close(w, z, rtol=0, atol=1e-12)
