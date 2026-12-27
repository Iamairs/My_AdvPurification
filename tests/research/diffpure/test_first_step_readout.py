"""Synthetic tests of post-hoc diagnostics, without model weights, training or test data."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from advpur.research.diffpure import first_step_readout as op

HERE = Path(__file__).resolve().parents[3]/"scripts/research/diffpure/first_step_readout"
# These legacy scripts import their siblings by short name and mutate the search path.
# Keep both the path and the script import cache isolated from other suites.
_before = set(sys.modules)
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import archives
    import direction
    import factors
    import probes
    import swap
for _key in set(sys.modules)-_before:
    _file = getattr(sys.modules[_key], "__file__", None)
    if _file and Path(_file).is_relative_to(HERE.parent):
        sys.modules.pop(_key)


def test_contrast_preserves_margins_and_orthogonal_energy():
    g = torch.Generator().manual_seed(1)
    w = torch.randn((4, 18), generator=g, dtype=torch.double)
    b = torch.randn((4,), generator=g, dtype=torch.double)
    u, v = torch.randn((2, 19, 18), generator=g, dtype=torch.double)
    basis = op.decision_basis(w)
    assert basis.shape == (18, 3)
    q = op.project(u, basis)
    y = torch.arange(len(u)) % 4
    torch.testing.assert_close(op.margin(u@w.T+b, y), op.margin(q@w.T+b, y))
    whole, p, rest = op.portions(u, v, basis)
    torch.testing.assert_close(whole, p+rest)
    assert op.decision_basis(w[:1].expand(4, -1)).shape[1] == 0
    assert (op.margin(torch.eye(4), torch.arange(4)) == 1.).all()
    assert op.margin(torch.tensor([[0., 1., 1.]]), torch.tensor([1])).item() == 0.
    with pytest.raises(ValueError):
        op.margin(w, torch.arange(5))


def test_retrieval_never_uses_another_class_and_handles_ties():
    h = torch.eye(5)
    y = torch.tensor([0, 0, 0, 1, 1])
    correct = op.retrieval(h, h, y)
    assert (correct["rank"] == 1).all() and correct["top1"].sum() == 5
    ties = op.retrieval(torch.ones_like(h), h, y)
    assert ties["top1"].sum().item() == pytest.approx(2)
    assert ties["rank"].tolist() == [2., 2., 2., 1.5, 1.5]
    q = h.clone()
    q[0] = 4*h[3]+h[0]
    assert op.retrieval(q, h, y)["top1"][0] == 1.
    with pytest.raises(ValueError):
        op.retrieval(q, h, torch.arange(5))


def test_variance_drift_and_within_class_skill_have_different_references():
    y = torch.tensor([0, 0, 1, 1])
    a = torch.tensor([[-2., 1.], [-2., -1.], [2., 1.], [2., -1.]])
    centers = a.clone()
    centers[:, 1] = 0.
    assert op.centered_fraction(a, y) == pytest.approx(.8)
    assert op.clean_fraction(a+10., a, y) == pytest.approx(1.)
    assert op.clean_fraction(centers, a, y) == pytest.approx(0.)
    assert op.drift(centers, a) == pytest.approx(.2)
    assert op.drift(centers*3, a*3) == pytest.approx(.2)
    with pytest.raises(ValueError):
        op.drift(a, centers[1:])
    with pytest.raises(ValueError):
        op.drift(a, torch.zeros_like(a))


def test_teacher_assignment_changes_only_intended_training_pairs():
    h = torch.eye(12)
    y = torch.arange(6).repeat_interleave(2)
    within = probes.targets(h, y, "within")
    assert torch.equal(within.argmax(1), torch.arange(12) ^ 1)
    assert torch.equal(probes.targets(h, y, "full"), h)
    assert torch.equal(probes.targets(h, y, "center"), (within+h)*.5)
    assert (probes.targets(h, y, "shuffle").argmax(1) != torch.arange(12)).all()
    x = torch.arange(2048).view(2, 1024)
    assert torch.equal(probes.features(x, "means")+probes.features(x, "std"), x)
    with pytest.raises(ValueError):
        probes.targets(h, y, "unknown")


def test_paired_pixels_and_controlled_noise_magnitude():
    gen = torch.Generator().manual_seed(44)
    e = torch.randn((3, 1, 128, 128), generator=gen, dtype=torch.double)
    x = torch.full_like(e, .5)
    eps = torch.randn(x.shape, generator=gen, dtype=e.dtype)
    sigma = {"100": .01, "180": .02}
    first = x+.01*e-.02*eps
    records = {q: dict(image=first, eps=eps) for q in factors.LEVELS}
    imgs = factors.transforms(x, e, records, sigma)
    assert tuple(imgs) == factors.NAMES
    torch.testing.assert_close(imgs["lower"], x+.01*(e-eps))
    for k in ("known", "shifted"):
        torch.testing.assert_close(op.pixel_rms(imgs["gaussian"]-imgs[k]), op.pixel_rms(.02*eps))
    torch.testing.assert_close(op.response_change(-.2*e, e), torch.full((3,), -.2, dtype=torch.double))
    assert op.pixel_rms(torch.full_like(e, 8/255)).mean().item() == pytest.approx(8.)


def test_archive_rejects_missing_repeat_or_misaligned_labels():
    rows = [dict(sample="b", label="1", v="2"), dict(sample="a", label="0", v="3")]
    ids = ["a", "b"]
    y = np.array([0, 1])
    np.testing.assert_array_equal(archives.align(rows, ids, y, "v"), [3, 2])
    with pytest.raises(ValueError):
        archives.align(rows*2, ids, y, "v")
    with pytest.raises(AssertionError):
        archives.align(rows, ids, 1-y, "v")
    results = archives.paired(y == 0, y == 1, archives.draws(y))
    assert results["rescued"] == results["lost"] == 1
    assert results["low"] == results["high"] == 0


def test_swapped_offsets_have_equal_length_and_leave_base_fixed():
    a = torch.full((2, 1, 6, 6), .4)
    b = a+.1
    d1 = torch.tensor([.07, .03])[:, None, None, None].expand_as(a)
    d2 = torch.tensor([-.02, -.09])[:, None, None, None].expand_as(a)
    images = dict(clean=dict(lower=a, first=b), pgd=dict(lower=a+d1, first=b+d2))
    data = {(k, case, src): x for k, case, src, x, _, _ in swap.matched_views(images)}
    assert len(data) == 12
    for k, base in images["clean"].items():
        torch.testing.assert_close(data[k, "natural", k], images["pgd"][k])
        first = data[k, "equal", "first"]-base
        second = data[k, "equal", "lower"]-base
        torch.testing.assert_close(first, -second)
        torch.testing.assert_close(data[k, "reversed", "first"], base+second)
        torch.testing.assert_close(first.abs(), torch.minimum(d1.abs(), d2.abs()))
    with pytest.raises(ValueError):
        swap.equalize({"first": d1, "lower": torch.zeros_like(d2)})


def test_direction_removal_preserves_orthogonal_response_and_flip_preserves_norm():
    delta = torch.tensor([[[[.25, 0.]]]])
    h = torch.tensor([[[[-.125, .33]]]])
    parts = direction.decompose(h, delta)
    torch.testing.assert_close(parts["parallel"], -.5*delta)
    torch.testing.assert_close(parts["orthogonal"], torch.tensor([[[[0., .33]]]]))
    torch.testing.assert_close(parts["reverse_parallel"], h+delta)
    torch.testing.assert_close(op.pixel_rms(h), op.pixel_rms(parts["reverse_parallel"]))
    with pytest.raises(ValueError):
        direction.decompose(h, torch.zeros_like(delta))
