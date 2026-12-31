"""Small CPU checks. No classifier, GPU or MSTAR release needed."""
from types import SimpleNamespace

import pytest
import torch

from advpur.research.diffpure.mstar_linear.local_preconditioning import model, moments as mo
from advpur.research.diffpure.mstar_linear.local_preconditioning.diagnose import (
    decomposition, matching_indices,
)


def pairs():
    g = torch.Generator().manual_seed(7)
    x = torch.rand((12, 1, 16, 16), generator=g)
    y = (x+torch.randn(x.shape, generator=g)*.02).clamp(0, 1)
    return SimpleNamespace(clean=x, observed=y, ids=[f"train/{i}" for i in range(len(x))])


def test_scale_and_location():
    x = pairs().clean
    m, s = mo.stats(x, 4)
    assert m.shape == (12, 1, 4, 4)
    patches = torch.nn.functional.unfold(x, 4, stride=4)
    torch.testing.assert_close(s.flatten(1), patches.std(1, correction=0))
    torch.testing.assert_close(mo.full(m, 4), torch.nn.functional.avg_pool2d(x, 4).repeat_interleave(
        4, 2).repeat_interleave(4, 3))
    shifted = mo.stats(x, 4, 2)[0]
    torch.testing.assert_close(mo.full(shifted, 4, 2), mo.full(
        mo.stats(x.roll((-2, -2), (-2, -1)), 4)[0], 4).roll((2, 2), (-2, -1)))


def test_paired_moments_and_exact_mixture():
    chips = pairs()
    record = mo.fit(chips, 4, 8)
    truth = .75*mo.products(chips.clean, chips.observed, 4)+.25*mo.products(chips.clean, chips.clean, 4)
    torch.testing.assert_close(torch.tensor(record["overall"]), truth.mean(0))
    table = torch.tensor(record["knots"], dtype=torch.float64)
    a, b, c = table.unbind(1)
    s = b.sqrt()
    for sigma in (.005, .12, .3):
        k, r = mo.coefficients(*mo.maps(s, record, "paired"), sigma)
        torch.testing.assert_close(k, c/(b+sigma**2))
        torch.testing.assert_close(r**2, a-c**2/(b+sigma**2))
    chips.ids[0] = "val/0"
    with pytest.raises(ValueError):
        mo.fit(chips, 4, 8)


def test_finite_gradients_and_negative_controls():
    record = mo.fit(pairs(), 4, 8)
    x = pairs().observed
    x[0] = .5
    x.requires_grad_(True)
    m, s = mo.stats(x, 4)
    k, r = mo.coefficients(*mo.maps(s, record, "paired"), .1)
    grad, = torch.autograd.grad((m+k+r).sum(), x)
    assert grad.isfinite().all() and grad.abs().sum() > 0
    for perm in matching_indices(x, m, s, 4):
        assert torch.equal(perm.sort(1).values, torch.arange(16).expand(len(x), -1))


def test_decomposition():
    data = pairs()
    parts = decomposition(torch.cat((data.observed, data.clean)), data.clean)
    torch.testing.assert_close(parts["clean"], parts["remaining"])
    torch.testing.assert_close(parts["cross"], -2*parts["clean"])
    assert not parts["total"].any()


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))])

    def forward(self, x, t):
        return self.input_blocks[0](x)


def process():
    a = torch.linspace(.9999, .93, 24, dtype=torch.float64)
    return SimpleNamespace(model_mean_type=SimpleNamespace(name="EPSILON"), rescale_timesteps=False,
                           timestep_map=list(range(24)), num_timesteps=24, alphas_cumprod=a,
                           sqrt_recip_alphas_cumprod=a.rsqrt(), sqrt_recipm1_alphas_cumprod=(1/a-1).sqrt())


@pytest.mark.parametrize("method", model.METHODS)
def test_original_initialization_and_chain_gradients(method):
    x = pairs().observed[:1].clone().requires_grad_(True)
    net = Tiny()
    original = net(x, None)
    record = mo.fit(pairs(), 4, 8)
    denoiser = model.Denoiser(net, process(), record, method).eval().requires_grad_(False)
    ctx = model.context(x, record, method)
    inp = torch.cat((x, ctx[0]), 1) if ctx else x
    torch.testing.assert_close(net(inp, None), original)
    z = torch.randn_like(x)
    result = denoiser(x, z, 24)
    assert result.min() >= 0 and result.max() <= 1
    gx, = torch.autograd.grad(result.mean(), x)
    assert gx.isfinite().all() and gx.abs().sum() > 0
    with torch.no_grad():
        torch.testing.assert_close(result, denoiser(x, z, 24))
    if method in ("paired", "global", "gaussian"):
        a, b = .8, .6
        state = (x*2-1)*a+b*z
        eps = denoiser.epsilon(state, None, (a, b), ctx)
        recover = (state/a+1)*.5-b/(2*a)*eps
        k, r = mo.coefficients(*ctx[2:], b/(2*a))
        m, k, r = [mo.full(v, 4) for v in (ctx[1], k, r)]
        expected = m+k*(x+b/(2*a)*z-m)-r*net(torch.cat((state, ctx[0]), 1), None)[:, :1]
        torch.testing.assert_close(recover, expected, atol=1e-6, rtol=1e-6)


def test_paired_report_does_not_count_easier_inputs():
    import numpy as np
    from advpur.research.diffpure.mstar_linear.local_preconditioning import report

    labels = np.array([0, 1, 2])
    clean = {k: labels.copy() for k in report.ev.READERS}
    raw = {k: np.array([2, 1, 0]) for k in report.ev.READERS}
    out = {k: labels.copy() for k in report.ev.READERS}
    clean["resnet18"][2] = 0
    for k in report.QUALITY:
        raw[k] = np.ones(3)
        out[k] = np.zeros(3) if k == "rmse" else np.full(3, 2.)
    result = report.paired_values(out, raw, clean, clean, labels, "resnet18")
    assert result["all_strict"].tolist() == [True, False, False]
    assert result["clean_before"].tolist() == [True, True, False]
    assert report.pooled({"a": result, "b": result})["improved_pair"].tolist() == [1., 0., 0.]


def test_archive_strict_rows(tmp_path):
    import csv
    import gzip
    import numpy as np
    from advpur.research.diffpure.mstar_linear.local_preconditioning import report

    vals = dict(rmse=np.array([1., 2.]), ssim=np.array([.6, .8]), resnet18=np.array([2, 3]))
    file = tmp_path/"evidence.csv.gz"
    report.save_details(file, {("a", "clean"): vals, ("a", "pgd"): dict(vals, residual=vals["rmse"],
                        cross=vals["rmse"], projection=vals["rmse"])})
    with gzip.open(file, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0]["cross"] == "" and rows[-1]["cross"] == "2"


@pytest.mark.parametrize("method", ["regression", "full_input"])
def test_other_controls(method):
    from advpur.research.diffpure.mstar_linear.local_preconditioning.controls import Control

    x = pairs().observed[:1].requires_grad_()
    noise = torch.randn_like(x)
    net = Control(Tiny(), process(), method, 4).eval().requires_grad_(False)
    y = net(x, noise, 24)
    grad, = torch.autograd.grad(y.sum(), x)
    assert grad.isfinite().all() and grad.abs().sum() > 0
    with torch.no_grad():
        torch.testing.assert_close(net(x, noise, 24), y)
        assert torch.equal(net(x, -noise, 24), y) == (method == "regression")


def test_energy_decomposition_and_seams():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import structure

    d = pairs()
    x, y = d.clean, d.observed
    for v in (x, y, x*0+.5, x.roll(3, -2)):
        stats = structure.parts(x, v, 4)
        torch.testing.assert_close(stats["mse"], stats["mean_error"]+stats["scale_error"]+stats["alignment_error"],
                                   atol=.01, rtol=1e-5)
    ramp = torch.arange(16).float()[None, None, :, None].expand(1, 1, 16, 16)
    torch.testing.assert_close(structure.seam(ramp, 4), torch.ones(1))


def test_export_and_standalone_verification(tmp_path, monkeypatch):
    """Exercise the exact code path for CSV, tensors, clean pairing, gzip and confidence intervals."""
    from pathlib import Path
    import runpy
    from advpur.research.diffpure.mstar_linear.local_preconditioning import (
        evaluate as ev, protocol as p, report, structure,
    )

    class Classifier(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.one_hot((x.mean((1, 2, 3))*10).long().clamp(0, 9), 10).float()

    data = pairs()
    chips = p.resources.Chips(data.clean[:10], torch.arange(10), [f"val/{j}" for j in range(10)], {},
                              data.observed[:10])
    cfg = {"local_preconditioning": {"output": str(tmp_path/"output")}}
    monkeypatch.setattr(p, "RESULTS", tmp_path/"tables")
    nets = {k: Classifier() for k in ev.READERS}
    fields = torch.randn_like(chips.clean)
    groups = {"clean": chips.clean, "resnet18/pgd10": chips.observed}
    runs = [("raw", 120), ("direct", 120)]
    for name, level in runs:
        class Dummy:
            method = "direct"

            def __call__(self, x, noise, step):
                return (x+noise*.02).clamp(0, 1)

        meta = dict(variant=name, level=level, seed=123, n=10, split="pilot", ids=chips.ids, fields="z",
                    groups={k: p.tensor_digest([v]) for k, v in groups.items()}, labels=chips.labels.tolist(),
                    dataset="toy", manifest="mock", readers=list(nets), splits={}, batch=5, statistics="smoke",
                    arithmetic={"policy": "strict_fp32"}, code="test", weights="mock")
        ev.persist(ev.cache(cfg, "pilot", name, level, 123), meta, Dummy(), groups, chips,
                   fields, nets, torch.device("cpu"), level, name, 5)
    report.summarize(cfg, "pilot", runs, 123, "toy")
    structure.cache_parts(cfg, "pilot", runs, 123, "toy")
    path = Path(__file__).resolve().parents[3]/"scripts/research/diffpure/mstar_linear/local_preconditioning/verify.py"
    check = runpy.run_path(str(path))["check"]
    check.__globals__["BASE"] = p.RESULTS
    check("toy")


def test_choose_locks_validation_tradeoff():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import selection

    options = dict(accuracy_margin=.01, levels=[20, 60, 90, 120])
    rows = []
    for name in model.METHODS:
        for i, level in enumerate(options["levels"]):
            accuracy = [.3, .69, .70, .70][i] if name != "global" else [.4, .42, .52, .51][i]
            rows.append(dict(run=f"{name}_{level}", origin=accuracy, ssim=1.-i/10))
    result = selection.choose(options, rows)["selection"]
    assert result["paired"]["run"] == "paired_60" and result["paired"]["feasible"]
    assert result["global"]["run"] == "global_90" and not result["global"]["feasible"]


def test_existing_full_chain_budget_with_fresh_fields(monkeypatch):
    from advpur.research.diffpure.mstar_linear.local_preconditioning import adaptive

    class Small(torch.nn.Module):
        def forward(self, x, z, level):
            return (x+z*.01).clamp(0, 1)

    class Head(torch.nn.Module):
        def forward(self, x):
            return x.flatten(1)[:, :10]

    recipe = adaptive.settings() | {"steps": 2, "eot": 2}
    monkeypatch.setattr(adaptive, "settings", lambda: recipe)
    d = pairs()
    x, y = d.clean[:2], d.observed[:2]
    labels = torch.tensor([0, 1])
    results = adaptive.evaluate_pair(Small(), Head(), x, y, labels, 120, 181100)
    assert len(results) == 6 and all(0 <= row["correct_draws"] <= 4 for row in results)
    assert all(row["linf"] <= 8/255+2e-6 for row in results if row["condition"] == "adaptive")
    f = adaptive.Draws(Small(), Head(), 120, 123)
    first, second = f.image(x), f.image(x)
    assert not torch.equal(first, second)
    torch.testing.assert_close(first, adaptive.Draws(Small(), Head(), 120, 123).image(x))


def test_oracle_does_not_replace_the_wrong_path():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import oracle

    data = pairs()
    registry = mo.fit(data, 4, 8)
    a, b = (model.context(image, registry, "paired") for image in (data.observed, data.clean))
    assert oracle.splice(a, b, "late", 9) is a and oracle.splice(a, b, "late", 10) is b
    assert oracle.splice(a, b, "early", 10) is a and oracle.splice(a, b, "early", 9) is b
    for kind, m, v in (("mean_only", b, a), ("scale_only", a, b)):
        mixed = oracle.splice(a, b, kind, 0)
        assert mixed[1] is m[1] and mixed[2] is v[2] and mixed[4] is v[4]
        torch.testing.assert_close(mixed[0][:, 0], m[0][:, 0])
        torch.testing.assert_close(mixed[0][:, 1], v[0][:, 1])
    assert oracle.splice(a, b, "unet_only", 7)[1] is a[1]
    assert oracle.splice(a, b, "skip_only", 7)[0] is a[0]


def test_coefficient_swaps_and_trajectory_means():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import probes
    chips = pairs()
    stats = mo.fit(chips, 4, 8)
    y = chips.observed[:2].clone().requires_grad_(True)
    ctx = model.context(y, stats, "paired")
    z = torch.randn_like(y)
    est = torch.randn_like(z)
    ab = .8, .6
    unchanged = model.equivalent_epsilon(z, est, ab, ctx, 4)
    def value(key, index=14):
        return probes.substitute(ctx, z, est, ab, 4, y, index, key)
    for case in probes.SWAPS:
        assert value(case).isfinite().all()
        if case == "original" or case.startswith("late_"):
            torch.testing.assert_close(value(case, 9), unchanged, rtol=0, atol=0)
    gaussian = model.equivalent_epsilon(z, est, ab, model.context(y, stats, "gaussian"), 4)
    torch.testing.assert_close(value("gaussian_both"), gaussian)
    torch.testing.assert_close(value("gaussian_k")+value("gaussian_r"), unchanged+gaussian)
    torch.testing.assert_close(value("late_previous"), unchanged)
    torch.testing.assert_close(value("late_gaussian_k"), value("gaussian_k"))
    torch.testing.assert_close(value("late_gaussian_r"), value("gaussian_r"))
    network = model.Denoiser(Tiny(), process(), stats, "paired").eval().requires_grad_(False)
    torch.testing.assert_close(probes.replay(network, y, z, 24, "original"), network(y, z, 24))
    gx, = torch.autograd.grad(probes.replay(network, y, z, 24, "late_previous").mean(), y)
    assert gx.isfinite().all() and gx.abs().sum() > 0


@pytest.mark.parametrize("case", ["full", "local", "half"])
def test_known_noise_projection_removes_only_the_centered_component(case):
    from advpur.research.diffpure.mstar_linear.local_preconditioning.probes import project
    noise = torch.randn((4, 1, 16, 16), generator=torch.Generator().manual_seed(544))
    mean = mo.full(mo.stats(noise, 4)[0], 4)
    image = (.4+.02*noise).requires_grad_(True)
    result = project(image, noise, case, 4)
    target = .4+.02*mean
    if case == "half":
        target = (image+target)/2
    torch.testing.assert_close(result, target)
    torch.testing.assert_close(mo.stats(result, 4)[0], mo.stats(image, 4)[0])
    torch.testing.assert_close(project(image, torch.ones_like(noise), case, 4), image)
    torch.testing.assert_close(project(image[:1], noise[:1], case, 4), result[:1])
    gy, = torch.autograd.grad(result.sum(), image)
    assert gy.isfinite().all() and gy.abs().sum() > 0


def test_alignment_terms_and_attack_energy():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import mechanism, structure
    x, y = pairs().clean, pairs().observed
    x[0] = .5
    y[1] = .1
    b = x.flip(-2)
    parts = mechanism.tile_summary(x, y, b, 4)
    target = structure.parts(x, y, 4)["alignment_error"]-structure.parts(x, b, 4)["alignment_error"]
    torch.testing.assert_close(parts["amplitude_part"]+parts["correlation_part"],
                               target.double(), rtol=1.e-5, atol=.01)
    assert (parts["invalid_correlation"][0] == 1).all()
    assert parts["correlation"].abs().max() <= 1+1e-10
    v = mechanism.response(x, y, x, x+.7*(y-x), 4)
    out = mechanism.aggregate(mechanism.chips(v))
    assert out["mean_slope"] == pytest.approx(.7, abs=1.e-5)
    assert out["detail_slope"] == pytest.approx(.7, abs=1.e-5)
    assert out["output_mean"]+out["output_detail"] == pytest.approx(float(((x-y)*255).square().mean())*.49)


@pytest.mark.parametrize("shift", [0, 4])
def test_three_orthogonal_response_terms(shift):
    from advpur.research.diffpure.mstar_linear.local_preconditioning import components
    x = pairs().clean.double()
    x[0] = .25
    y = .7*x+.2
    m, k, h = components.split_response(x, y, 8, shift)
    torch.testing.assert_close(m+k+h, y-x)
    torch.testing.assert_close(h, torch.zeros_like(x))
    torch.testing.assert_close(k[0], torch.zeros_like(k[0]))
    m, k, h = components.split_response(x, pairs().observed.double(), 8, shift)
    for inner in (m*k, m*h, k*h):
        torch.testing.assert_close(inner.flatten(1).sum(1), torch.zeros(len(x), dtype=x.dtype))


def test_shapley_sums_and_interactions():
    import numpy as np
    from advpur.research.diffpure.mstar_linear.local_preconditioning import components
    values = [[(i & 1)*3-(i >> 1 & 1)*2+(i >> 2 & 1), float(i & 3 == 3)] for i in range(8)]
    np.testing.assert_allclose(components.shapley(values), [[3., .5], [-2., .5], [1., 0.]])
    with pytest.raises(ValueError):
        components.shapley(values[1:])


def test_region_contributions_partition_the_original_ssim():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import regions
    from advpur.research.diffpure.reference_mechanism.image_measures import structural_similarity
    x, y = pairs().clean, pairs().observed
    boxes = torch.zeros_like(x, dtype=torch.bool)
    boxes[:, :, 5:6, 6:7] = True
    mask = regions.roi_maps(x, (50., 85.), boxes)
    assert mask["in_box"].sum() == len(x)
    assert not (mask["outside"] & (mask["in_box"] | mask["near_box"])).any()
    direct = regions.ssim_map(y, x)
    paired = regions.ssim_map(x, x)
    torch.testing.assert_close(direct.flatten(1).mean(1), structural_similarity(y, x))
    table = regions.statistics(dict(direct=direct, paired=paired), mask)
    rows, chips = regions.finish([table], "mock", "clean", len(x))
    assert len(chips) == 6*len(x)
    for subset in (rows[:3], rows[3:]):
        assert sum(r["coverage"] for r in subset) == pytest.approx(1.)
        assert sum(r["contribution"] for r in subset) == pytest.approx(float((paired-direct).mean()), abs=1.e-6)


def test_noise_direction_at_fixed_contrast():
    from advpur.research.diffpure.mstar_linear.local_preconditioning.contrast import reconstruct
    from advpur.research.diffpure.mstar_linear.local_preconditioning.probes import project
    y = pairs().observed[:3]
    y[0] = .5
    y.requires_grad_(True)
    z = torch.randn(y.shape, generator=torch.Generator().manual_seed(305))
    before = mo.stats(y)
    for rate in (.125, .25, .5, 1.):
        after = reconstruct(y, z, rate, clamp=False)
        torch.testing.assert_close(mo.stats(after), before)
        torch.testing.assert_close(reconstruct(y, z, rate)[:1], y[:1])
        torch.testing.assert_close(reconstruct(y, z, rate, "shifted"), reconstruct(y, z.roll((8, 8), (-2, -1)), rate))
    torch.testing.assert_close(reconstruct(y, z, 1., "mean_only"), project(y, z, "local"))
    torch.testing.assert_close(reconstruct(y, y, 1.), y)
    grad, = torch.autograd.grad(reconstruct(y, z, .5).mean(), y)
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_frozen_candidate_excludes_failed_checks_and_alternative_model():
    from advpur.research.diffpure.mstar_linear.local_preconditioning.contrast import choose
    row = dict(model="direct", case="none", hit=94, clean=99, ssim=.48, rmse=19.6, edge_cos=.6, bright_iou=.705)
    a = dict(row, case="preserve", ssim=.51, rmse=18., strength=.125)
    b = dict(a, ssim=.55, strength=.25)
    assert choose([row, dict(b, model="paired"), dict(a, hit=92), dict(a, clean=97), dict(a, edge_cos=.59)]) is None
    assert choose([row, dict(a, case="mean_only"), dict(b, bright_iou=.704)]) is None
    assert choose([row, a, b]) == .25


def test_ddim_transport_equals_clipped_expansion():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import transport
    g = torch.Generator().manual_seed(778)
    rand = lambda *sizes: torch.rand(sizes, generator=g, dtype=torch.float64)
    k, noise, m, u0 = rand(20, 7), torch.linspace(.22, .001, 20, dtype=torch.float64), rand(7), rand(7)
    terms = rand(20, 7)-.5
    initial, injections = transport.weights(k, noise)
    h = torch.zeros_like(u0)
    u = u0.clone()
    for i in range(20):
        ratio = noise[i+1]/noise[i] if i < 19 else 0
        estimate = m+k[i]*(u-m)+terms[i]
        clipped = estimate.clamp(0, 1)
        h = (ratio+(1-ratio)*k[i])*h+(1-ratio)*(terms[i]+(clipped-estimate))
        u = ratio*u+(1-ratio)*clipped
    torch.testing.assert_close(u, u0*initial+m*injections.sum(0)+h)
    unit, zeros = transport.weights(torch.ones_like(k), noise)
    torch.testing.assert_close(unit, torch.ones_like(m))
    torch.testing.assert_close(zeros, torch.zeros_like(k))
    with pytest.raises(ValueError):
        transport.weights(k, noise.flip(0))


def test_two_draw_decomposition_can_have_negative_cross_product():
    from advpur.research.diffpure.mstar_linear.local_preconditioning.fields import partition
    import numpy as np
    x = pairs().clean
    same = partition(x, x)
    np.testing.assert_allclose(same["total"], same["shared"])
    assert not np.any(same["changing"])
    opposite = partition(x, -x)
    np.testing.assert_allclose(opposite["total"], -opposite["shared"])
    np.testing.assert_allclose(opposite["changing"], 2*opposite["total"])
    np.testing.assert_allclose(opposite["changing"], opposite["mean_changing"]+opposite["detail_changing"])
    np.testing.assert_allclose(opposite["shared"], opposite["mean_shared"]+opposite["detail_shared"])
