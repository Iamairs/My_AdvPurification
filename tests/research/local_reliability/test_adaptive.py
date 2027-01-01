"""低噪观测、同权重路径和位移不依赖的 Haar 能量核查。"""
import numpy as np
import pytest
import torch

from advpur.research.local_reliability import adaptive as a, balance, path_control as pc, residual_scales, sampler as s
from test_local_reliability import Counter, inputs, process


def test_observable_inner_product_and_risk():
    x, z = inputs()
    net = s.Purifier(Counter(), process(), use_checkpoint=False)
    u, v = (a.observe(net, x, sign*z, 12) for sign in (1, -1))
    torch.testing.assert_close(u.even, v.even)
    torch.testing.assert_close(u.odd, -v.odd)
    stats = balance.statistics(u, z, balance.sigma(net, 12))
    expected = (u.correction*v.correction).flatten(1).mean(1)*255.**2
    torch.testing.assert_close(stats["agreement"], expected)
    torch.testing.assert_close(stats["observed"], .5*255.**2*(
        u.correction.square()+v.correction.square()).flatten(1).mean(1))
    for name, val in balance.statistics(v, -z, balance.sigma(net, 12)).items():
        torch.testing.assert_close(stats[name], val)
    with pytest.raises(ValueError):
        a.observe(net, x, z, 120)


@pytest.mark.parametrize("level", [20, 60, 120])
def test_positive_path_is_exactly_the_prior_comparison(level):
    x, z = inputs()
    net = s.Purifier(Counter(), process(), use_checkpoint=False)
    x.requires_grad_(True)
    ref = net(x, z, s.Plan(prior="direct75_120", level=level, field="uniform", reference="positive"))
    out = pc.run(net, x, z, pc.PathSpec(level))
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    grad = torch.autograd.grad(out.sum(), x)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    plain = pc.run(net, x, z, pc.PathSpec(level, scale=0))
    torch.testing.assert_close(plain, net(x, z, s.Plan(level=level, stage="plain", field="uniform")))
    with pytest.raises(ValueError):
        pc.PathSpec(level, scale=np.nan)


def test_shift_free_haar_energy_and_symmetry():
    x, z = inputs()
    mean = torch.nn.functional.avg_pool2d(x.square(), 2, 1).flatten(1).mean(1)
    torch.testing.assert_close(residual_scales.moments(x).sum(1), mean)
    for y in (x.flip(-2), x.flip(-1), x.transpose(-1, -2)):
        torch.testing.assert_close(residual_scales.moments(y), residual_scales.moments(x))
    v = residual_scales.balance(a.Probe(x, .5*z), z, .5)
    torch.testing.assert_close(v, residual_scales.moments(x)*255.**2)

def test_shared_estimate_and_gradients():
    from advpur.research.local_reliability import consensus as co

    x, z = inputs()
    x.requires_grad_(True)
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    outcomes = co.branches(chain, x, z, [119, 38, 13, 0, -1])
    single, mirror = co.paired_outputs(chain, x, z)
    torch.testing.assert_close(outcomes[119], single, atol=0., rtol=0.)
    torch.testing.assert_close(single, pc.run(chain, x, z, pc.PathSpec(120)), rtol=0., atol=0.)
    torch.testing.assert_close(mirror, pc.run(chain, x, -z, pc.PathSpec(120)), rtol=0., atol=0.)
    torch.testing.assert_close(outcomes[13], co.branches(chain, x, z, [13])[13], rtol=0., atol=0.)
    torch.testing.assert_close(outcomes[-1], co.branches(chain, x, -z, [-1])[-1])
    gradient = torch.autograd.grad(sum(v.mean() for v in outcomes.values()), x)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    with pytest.raises(ValueError):
        co.branches(chain, x, z, [12])


def test_noise_difference_on_the_shared_prefix():
    from advpur.research.local_reliability import consensus as co

    x, z = inputs()
    board = s.Schedule(process(), 120)
    left, right = board.start(x, z), board.start(x, -z)
    for i, t in enumerate(board.grid):
        torch.testing.assert_close(left-right, 2*board.ab[t][1]*z)
        common = x*2-1
        left = co.advance(board, left, i, common)
        right = co.advance(board, right, i, common)
    torch.testing.assert_close(left, right, rtol=0., atol=0.)

@pytest.mark.parametrize("window", [None, 3, 5, 9])
def test_variance_identity_and_sign_symmetry(window):
    from advpur.research.local_reliability import moment_restore as m

    x, z = inputs()
    y = (x+.15*z).clamp(0., 1.)
    info = m.measure(x, y, window)
    vp, vn = [m.moments(row, window)[1] for row in (x, y)]
    torch.testing.assert_close((vp+vn)*.5, info.var+info.lost)
    torch.testing.assert_close(info.restored(), m.measure(y, x, window).restored())
    torch.testing.assert_close(info.restored(0.), .5*(x+y))
    torch.testing.assert_close(m.measure(x, x, window).restored(), x)
    with pytest.raises(ValueError):
        m.measure(x, y, 4)


def test_moment_gradient_and_degenerate_window():
    from advpur.research.local_reliability import moment_restore as m

    x, z = inputs()
    x.requires_grad_(True)
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    out = m.purify(chain, x, z)
    torch.testing.assert_close(out, m.purify(chain, x, -z))
    grad = torch.autograd.grad(out.sum(), x)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    v = torch.ones_like(x, requires_grad=True)
    q = m.measure(.75*v, .25*v).restored()
    torch.testing.assert_close(q, v*.5)
    assert torch.autograd.grad(q.sum(), v)[0].isfinite().all()

def test_window_projection_is_differentiable():
    from advpur.research.local_reliability import variance_path as vp
    from advpur.research.local_reliability import moment_restore as m, shrinkage as sh

    x, z = inputs()
    x.requires_grad_(True)
    y = (x+.1*z).clamp(0., 1.)
    v = m.measure(x, y)
    torch.testing.assert_close(vp.match(x, y, 1., mean_mix=True, project=False), x)
    # 开启投影后目标方差为两路平均，通常与单路 x 的方差不同。
    mx, vx = m.moments(x, 5)
    expected = (mx+(x-mx)*((v.var+v.lost+1.e-8)/(vx+1.e-8)).sqrt()).clamp(0, 1)
    torch.testing.assert_close(vp.match(x, y, 1., mean_mix=True), expected)
    for mode in ("share", "negative", "power", "std"):
        w = sh.weight(v, mode)
        assert w.min() >= 0 and w.max() <= 1
        r = sh.texture(v, w)
        assert r.min() >= 0 and r.max() <= 1
        vals = torch.autograd.grad(r.square().mean(), x, retain_graph=True)[0]
        assert torch.isfinite(vals).all() and vals.norm() > 0
    torch.testing.assert_close(vp.match(x, y, 0.), v.restored(), atol=2.e-5, rtol=0)
    torch.testing.assert_close(sh.texture(v, 0.), v.restored(), atol=2.e-5, rtol=0)
    with pytest.raises(ValueError):
        vp.match(x, y, -1)
    with pytest.raises(ValueError):
        sh.weight(v, "unknown")

def test_router_uses_each_chip_and_only_one_grid_at_inference():
    from advpur.research.local_reliability import routing as r
    from scripts.research.local_reliability.adaptive import holdout, cohort

    assert cohort.settings()["calibration_rms255"] == r.CUTOFF
    x, z = inputs()
    net = Counter()
    chain = s.Purifier(net, process(), use_checkpoint=False)
    features = a.Probe(x.new_tensor([.01,.02,.03])[:, None], x.new_tensor([.04,.04,.02])[:, None])
    assert r.strong_mask(features).tolist() == [False,True,False]
    false = torch.tensor([False, True])
    choice = r.choose(false, x, z)
    torch.testing.assert_close(choice, torch.stack([x[0], z[1]]))
    with pytest.raises(ValueError):
        r.choose(false[:1], x, z)
    x.requires_grad_(True)
    result, levels = r.purify(chain, x, z, return_level=True)
    assert len(net.times) == 2+42*len(levels.unique())
    grad = torch.autograd.grad(result.mean(), x)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    with torch.no_grad():
        controls, details = holdout.scenarios(chain, x, z)
        assert tuple(controls) == holdout.METHODS
        torch.testing.assert_close(result, controls["adaptive"], rtol=0, atol=0)
        torch.testing.assert_close(levels, 60+60*details["high"].long())
        for i in range(len(x)):
            torch.testing.assert_close(r.purify(chain, x[i:i+1], z[i:i+1]), result[i:i+1])
        for k in ("local60", "local120", "contrast120"):
            torch.testing.assert_close(r.purify(chain, x, z, method=k), controls[k])
    with pytest.raises(ValueError):
        r.purify(chain, x, z, method="missing")

@pytest.mark.parametrize("method", ["local60", "local120", "contrast120", "adaptive"])
def test_two_path_entry_uses_one_model_and_keeps_branch_gradients(method):
    from scripts.research.local_reliability import purify
    from advpur.research.local_reliability import routing

    assert purify.weight_for(method) == "direct75_120"
    assert purify.weight_for("positive") == "direct75_20"
    x, z = inputs()
    x, z = x[:1].requires_grad_(True), z[:1]
    net = Counter()
    chain = s.Purifier(net, process(), use_checkpoint=False)
    y = purify.apply(chain, x, z, method)
    assert len(net.times) == (44 if method == "adaptive" else 42)
    with torch.no_grad():
        ref, level = routing.purify(chain, x, z, method=method, return_level=True)
    assert net.times[-20] == level.item()-1 and net.times[-1] == 0
    torch.testing.assert_close(y, ref, atol=0., rtol=0.)
    grad = torch.autograd.grad(y.square().sum(), x)[0]
    assert grad.isfinite().all() and grad.norm() > 0

def test_direction_projection_and_gradient():
    from advpur.research.local_reliability import texture_direction as d, moment_restore as m
    from scripts.research.local_reliability.adaptive.direction import experiment

    x, z = inputs()
    x.requires_grad_(True)
    mu, var = m.moments(x, 5)
    torch.testing.assert_close(d.project(x, mu, var), x)
    torch.testing.assert_close(d.project(x*.5+.1, mu, var), x)
    torch.testing.assert_close(d.project(torch.ones_like(x), mu, var), mu)
    torch.testing.assert_close(d.project(x, mu, 0*var), mu)
    with pytest.raises(ValueError):
        d.project(x, mu, var[0])
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    outs = experiment(chain, x, z)
    torch.testing.assert_close(outs["direction_center"], outs["contrast"])
    grad = torch.autograd.grad(sum(q.mean() for q in outs.values()), x)[0]
    assert grad.isfinite().all() and grad.norm() > 0

def test_oracle_moment_controls_are_matched_after_clipping():
    from scripts.research.local_reliability.adaptive import intervention as it

    x, z = inputs()
    y = (x+.02*z).clamp(0, 1)
    pos, neg = (x+.2*z).clamp(0, 1), (x-.1*z).clamp(0, 1)
    outputs, base = it.intervention(x,y,pos,neg)
    alternative, _ = it.intervention(x.flip(-1),y,pos,neg)
    torch.testing.assert_close(outputs["original_base"], x)
    torch.testing.assert_close(outputs["observed_both"], y)
    for name, val in outputs.items():
        if name.startswith("diffusion_"):
            torch.testing.assert_close(val, alternative[name])
    for key in ("diffusion","oracle","original"):
        distances = [it.magnitude(v-base[k]) for k,v in outputs.items() if k.startswith(key+"_equal_")]
        assert len(distances) >= 3
        for dist in distances[1:]:
            torch.testing.assert_close(dist, distances[0])
    torch.testing.assert_close(it.matched(x, {"a":x,"b":y})["b"], x)

def test_trajectory_direction_has_matching_endpoints_and_gradients():
    from advpur.research.local_reliability import trajectory_texture as t, consensus as co
    from scripts.research.local_reliability.adaptive import trajectory

    x,z = inputs()
    x.requires_grad_(True)
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    with torch.no_grad():
        low = a.observe(chain,x,z,1)
        pos, neg, images = t.intermediate(chain,x,z,low,trajectory.TIMES)
        u, v = co.paired_outputs(chain,x,z,low)
        torch.testing.assert_close(pos,u,atol=0.,rtol=0.)
        torch.testing.assert_close(neg,v,atol=0.,rtol=0.)
        torch.testing.assert_close(images[119], t.restart(chain,x,z,low,119),atol=0.,rtol=0.)
        torch.testing.assert_close(images[0], .5*(pos+neg))
        controls = trajectory.experiment(chain,x,z)
    for key in ("direct","restart","path"):
        for variance in ("terminal","probe1"):
            y = t.purify(chain,x,z,step=38,source=key,variance=variance)
            torch.testing.assert_close(y,controls[f"{key}_38_{variance}"])
            grad = torch.autograd.grad(y.square().mean(),x)[0]
            assert grad.isfinite().all() and grad.norm()>0
    with pytest.raises(ValueError):
        t.intermediate(chain,x,z,low,[120])

def test_recheck_matches_the_development_equations():
    from scripts.research.local_reliability.adaptive import recheck as r, trajectory
    from advpur.research.local_reliability import routing

    x,z = inputs()
    chain = s.Purifier(Counter(), process(), use_checkpoint=False)
    assert s.Schedule(chain.process, 120).grid[9] == 63
    variants = r.candidates(chain,x,z)
    assert tuple(variants) == r.METHODS
    old = trajectory.experiment(chain,x,z)
    for name,key in (("path63","path_63_terminal"), ("path119","path_119_terminal"),
                     ("restart63","restart_63_terminal"), ("direct63","direct_63_terminal"),
                     ("positive120","high"), ("contrast120","contrast")):
        torch.testing.assert_close(variants[name], old[key], rtol=0, atol=0)
    torch.testing.assert_close(variants["local120"], routing.purify(chain,x,z,method="local120"))

def test_snapshot_cli_preserves_full_paths():
    from scripts.research.local_reliability import purify
    from scripts.research.local_reliability.adaptive import recheck

    x, z = inputs()
    x.requires_grad_(True)
    net = Counter()
    chain = s.Purifier(net, process(), use_checkpoint=False)
    assert purify.weight_for("path63") == "direct75_120"
    result = purify.apply(chain, x, z, "path63")
    assert len(net.times)==42 and net.times.count(63)==2 and net.times.count(0)==2
    with torch.no_grad():
        expected = recheck.candidates(chain, x, z)["path63"]
    torch.testing.assert_close(result, expected, rtol=0., atol=0.)
    grad = torch.autograd.grad(result.mean(), x)[0]
    assert grad.isfinite().all() and grad.norm()>0
