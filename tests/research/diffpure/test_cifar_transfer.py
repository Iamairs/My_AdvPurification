import pytest
import torch
from advpur.research.diffpure.paired_displacement import cifar_transfer as tr


def sample():
    gen = torch.Generator().manual_seed(7)
    return {
        k: torch.rand(2, 3, 32, 32, generator=gen, requires_grad=True) for k in ("p1", "n1", "p20", "n20")
    }


def test_cross_and_candidate():
    v = sample()
    ref = tr.candidate(v)
    assert ref.shape == v["p1"].shape and ref.min() >= 0 and ref.max() <= 1
    torch.testing.assert_close(
        ref,
        dict(tr.candidates({**v, **{f"{a}{t}": v[a + "1"] for a in "pn" for t in (5, 10, 15)}}))[
            "first_window3"
        ],
    )
    flip = {k: v[("n" if k[0] == "p" else "p") + k[1:]] for k in v}
    torch.testing.assert_close(ref, tr.candidate(flip))
    torch.testing.assert_close(tr.cross(v, 1, 20), tr.cross(flip, 1, 20))
    torch.testing.assert_close(ref[:1, :1], tr.candidate({k: t[:1, :1] for k, t in v.items()}))
    for grad in torch.autograd.grad(ref.square().mean(), tuple(v.values())):
        assert grad.isfinite().all() and grad.norm() > 0


def test_flat_and_local_split():
    v = sample()
    const = {k: torch.full_like(t, 0.5) for k, t in v.items()}
    for kind in ("high", "low"):
        torch.testing.assert_close(tr.hybrid(const, kind, 3), const["p1"])
    torch.testing.assert_close(tr.candidate(const), const["p1"])
    early = tr.center(v, 1)
    late = tr.center(v, 20)
    smooth = torch.nn.functional.avg_pool2d(early - late, 3, 1, 1, count_include_pad=False)
    for name, tex in [("high", early - smooth), ("low", late + smooth)]:
        torch.testing.assert_close(tr.hybrid(v, name, 3), tr.m.project(tex, *tr.moments(v, 20)))


def test_direction_swap():
    v = sample()
    early, late = v["p1"], v["p20"]
    pert = v["n1"].detach().clone()
    pert[0] = 0
    move = tr.parallel(late - early, pert)
    assert torch.isfinite(move).all() and not move[0].any()
    torch.testing.assert_close(tr.parallel(late - move, pert), tr.parallel(early, pert))
    torch.testing.assert_close(tr.parallel(early + move, pert), tr.parallel(late, pert))
    torch.testing.assert_close(move, tr.parallel(late - early, -pert))


def test_shape_and_field():
    class Pur:
        noise_steps = 100

    with pytest.raises(ValueError):
        tr.purify(Pur(), torch.zeros(1, 1, 32, 32))
    with pytest.raises(ValueError):
        tr.purify(Pur(), torch.zeros(1, 3, 32, 32), torch.zeros(1, 1, 32, 32))
