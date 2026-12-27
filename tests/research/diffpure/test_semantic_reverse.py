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
