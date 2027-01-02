from pathlib import Path
import pytest
import torch

from advpur.research.diffpure.paired_displacement import cifar_channels as ch


def test_projections_are_orthogonal_and_reversible():
    x = torch.randn(4, 3, 7, 9, dtype=torch.float64)
    l, c = ch.intensity(x), ch.colour(x)
    torch.testing.assert_close(x, l + c)
    torch.testing.assert_close((l * c).sum(1), torch.zeros_like(x[:, 0]))
    torch.testing.assert_close(ch.intensity(l), l)
    torch.testing.assert_close(ch.colour(c), c)


def test_reflection_and_constants():
    x = torch.ones(2, 3, 7, 9)
    torch.testing.assert_close(ch.high(x), 0 * x)
    x.zero_()
    x[:, :, 0, 0] = 1
    w = torch.tensor([1, 2, 1], dtype=x.dtype)
    filt = (w[:, None] * w[None, :]) / 16
    expected = torch.nn.functional.conv2d(
        torch.nn.functional.pad(x, (1, 1, 1, 1), mode="reflect"),
        filt[None, None].expand(3, 1, 3, 3),
        groups=3,
    )
    torch.testing.assert_close(x - ch.high(x), expected)


def test_zero_residual_and_gradients():
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    terms = ch.changes(x, x, x, x, x)
    assert all(not t.any() for t in terms)
    out = ch.update(x, *terms)
    assert torch.equal(out, x)
    grad = torch.autograd.grad(out.sum(), x)[0]
    torch.testing.assert_close(grad, torch.ones_like(x))
    inputs = [torch.rand_like(x, requires_grad=True) for _ in range(5)]
    terms = ch.changes(*inputs)
    out = ch.update(inputs[0], *terms)
    assert 0 <= out.min() <= out.max() <= 1
    grads = torch.autograd.grad(out.square().mean(), inputs)
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    alone = ch.update(inputs[0][:1], *ch.changes(*(x[:1] for x in inputs)))
    torch.testing.assert_close(alone, out[:1])


def test_parseval_and_signed_response(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    import cifar_channels_dct as dct

    gen = torch.Generator().manual_seed(7)
    a, x = torch.rand(2, 5, 3, 32, 32, generator=gen, dtype=torch.float64)
    r, _ = dct.basis(x)
    torch.testing.assert_close(r @ r.T, torch.eye(32, dtype=x.dtype))
    data = dct.analyze({"raw": a, "rev": 2 * x - a}, {"raw": x, "rev": x}, x, ("raw", "rev"))
    raw = torch.tensor(data["raw"]["total"], dtype=x.dtype)
    dot = torch.tensor(data["rev"]["dot"], dtype=x.dtype)
    torch.testing.assert_close(raw, -dot)
    torch.testing.assert_close(raw.sum((1, 2)), ((a - x) * 255).square().mean((1, 2, 3)))
    with pytest.raises(ValueError):
        dct.basis(torch.zeros(2, 1, 32, 32))


def test_spatial_features_distinguish_shuffle_and_scale(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_channels_features import distance

    v = torch.arange(3 * 7 * 7, dtype=torch.float64).reshape(1, 3, 7, 7)
    moved = distance(v.flip(-1), v)
    assert moved["relative"].item() > 0
    assert moved["spread"].item() < 1.0e-10
    assert moved["pooled"].item() == pytest.approx(1.0)
    scaled = distance(v * 2, v)
    assert scaled["relative"].item() == pytest.approx(1.0)
    assert scaled["spread"].item() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        distance(v, v[:, :, :2])


def test_hook_cleanup(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_channels_features import Capture

    layers = {k: torch.nn.Identity() for k in ("conv1", "layer1", "layer4")}
    model = SimpleNamespace(training=False, backbone=SimpleNamespace(**layers))
    capture = Capture(model)
    with pytest.raises(RuntimeError):
        capture.observe(lambda: (_ for _ in ()).throw(RuntimeError("Test")))
    assert all(not m._forward_hooks for m in layers.values())

    def evaluate():
        for m in layers.values():
            m(torch.ones(1, 3, 3, 3))
        return {"pred": [0]}

    _, metrics = capture.observe(evaluate, baseline=True)
    assert len(metrics) == 9
    assert metrics["early_relative"] == [0.0]
    assert all(not m._forward_hooks for m in layers.values())


def test_activations_intervention_and_flat_channels(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_channels_swap import split, variants

    gen = torch.Generator().manual_seed(7)
    a, b = torch.rand(2, 4, 64, 5, 6, dtype=torch.float64, generator=gen)
    views = dict(variants(a, b))
    assert views["000"] is a and views["111"] is b
    moments = (split(a), split(b))
    for i in range(8):
        bits = f"{i:03b}"
        for j, value in enumerate(split(views[bits])):
            torch.testing.assert_close(value, moments[int(bits[j])][j])
    for key in ("nonnegative_001", "nonnegative_110", "scale", "undo_scale", "permuted"):
        assert (views[key] >= 0).all()
    torch.testing.assert_close(views["scale"].square().mean((2, 3)), b.square().mean((2, 3)))
    a[:, :, 0, :] = 0
    a[:, 0] = 0
    b[:, 1] = 0
    flat = dict(variants(a, b))
    assert all(t.isfinite().all() for t in flat.values())
    torch.testing.assert_close(flat["110"][:, 0], b[:, 0].mean((1, 2), keepdim=True).expand_as(b[:, 0]))
    torch.testing.assert_close(flat["001"][:, 1], a[:, 1].mean((1, 2), keepdim=True).expand_as(a[:, 1]))


def test_six_order_decomposition_interaction(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_channels_effects import decompose

    values = {}
    basis = np.array([[1.0, -2.0], [-3.0, 0.0]])
    for i in range(8):
        mask = f"{i:03b}"
        m, s, p = map(int, mask)
        values[mask] = 3 + basis * (m + 2 * s - p + 4 * m * p + 6 * m * s * p)
    d = decompose(values)
    for name, coefficient in dict(mean=5, spread=4, pattern=3, combined=8, shape=4, total=12).items():
        np.testing.assert_allclose(d[name], basis * coefficient)


def test_sign_even_gate_and_energy(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_channels_gate import gate, parity, factors

    gen = torch.Generator().manual_seed(7)
    a, b = torch.randn(2, 4, 12, 4, 6, dtype=torch.float64, generator=gen)
    p, n, z = (a + b).relu(), (a - b).relu(), a.relu()
    even, odd = parity(p, n, z)
    torch.testing.assert_close(even, gate(a, b))
    torch.testing.assert_close(even, parity(n, p, z)[0])
    torch.testing.assert_close(-odd, parity(n, p, z)[1])
    torch.testing.assert_close(even.square() + odd.square(), 0.5 * ((p - z).square() + (n - z).square()))
    torch.testing.assert_close(z + even + odd, p)
    torch.testing.assert_close(z + even - odd, n)
    linear = factors(a + b, a - b, a, a + 0.5 * b)
    assert max(linear["share"]) < 1.0e-25
    assert max(linear["pooled_share"]) < 1.0e-25
    same = factors(p, p, z, p)
    assert same["share"] == [1.0] * len(a)
    assert same["lower"] == [1.0] * len(a)
    assert not any(any(v) for v in factors(a, a, a, a).values())


def test_equal_channel_and_matched_edge(monkeypatch):
    from advpur.research.diffpure.paired_displacement import cifar_luma as lm

    gen = torch.Generator().manual_seed(7)
    a, b, d = tuple(torch.rand(3, 4, 3, 7, 9, dtype=torch.float64, generator=gen))
    d = (d - 0.5) / 10
    detail = ch.intensity(d)
    edge = lm.matched_edge(b, detail)
    torch.testing.assert_close(ch.colour(edge), torch.zeros_like(edge))
    torch.testing.assert_close(edge.square().mean((1, 2, 3)), detail.square().mean((1, 2, 3)))
    assert (detail.square().sum(1) <= d.square().sum(1) + 1.0e-14).all()
    assert lm.matched_edge(torch.zeros_like(d), detail).count_nonzero() == 0
    torch.testing.assert_close(lm.combine(a, b, d), ((a + b) * 0.5 + detail).clamp(0, 1))
    inputs = tuple(t.requires_grad_() for t in (a, b, d))
    blended = lm.blend(*inputs)
    torch.testing.assert_close(blended, ((a + b) * 0.5 + 0.5 * (detail + edge)).clamp(0, 1))
    torch.testing.assert_close(blended[:1], lm.blend(*(q[:1] for q in inputs)))
    grads = torch.autograd.grad(blended.square().mean(), inputs)
    assert all(v.isfinite().all() and v.norm() > 0 for v in grads)


def test_center_omission_in_bounded_fit(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_luma_score import fit

    q = torch.ones(1, 3, 7, 7, dtype=torch.float64)
    r = torch.zeros_like(q)
    r[:, :, 3, 3] = 1
    assert fit(q, r)[0, 0, 3, 3] == pytest.approx(1 / 25)
    assert fit(q, r, omit=True)[0, 0, 3, 3] == 0
    assert fit(q, r, omit=True)[0, 0, 4, 3] == pytest.approx(1 / 24)
    torch.testing.assert_close(fit(q, 2 * q), q)
    torch.testing.assert_close(fit(q, -0.5 * q, omit=True), -0.5 * q)
    assert fit(r * 0, q).count_nonzero() == 0


def test_archived_observations_roundtrip(monkeypatch, tmp_path):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_luma_archive import write_scores, load_scores

    target = tmp_path / "metrics.npz"
    data = {
        "group": {
            "metrics": [None, 0.25, 0.5],
            "pred": [0, 1, 7],
            "better": [True, False, True],
            "empty": {},
        }
    }
    write_scores(target, data)
    assert json.dumps(load_scores(target)) == json.dumps(data)
    with pytest.raises(ValueError):
        write_scores(target, {"lossy": [1 / 3, 0.5]})
    with pytest.raises(ValueError):
        write_scores(target, {"infinite": [float("inf"), 1.0]})


def test_pooled_bootstrap_preserves_batch_and_class(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts/research/diffpure/paired_displacement")
    )
    from cifar_luma_pool import stratum_weights

    groups = np.repeat(np.arange(3), 4)
    labels = np.tile(np.array([0, 1, 1, 0]), 3)
    w = stratum_weights(labels, groups, 50)
    for k in range(3):
        for j in range(2):
            np.testing.assert_allclose(w[:, (groups == k) & (labels == j)].sum(1), 1 / 6)
    np.testing.assert_allclose(w.sum(1), 1.0)
    with pytest.raises(ValueError):
        stratum_weights(labels, groups[:-1], 50)
    with pytest.raises(ValueError):
        stratum_weights(labels[:-3], groups[:-3], 50)
