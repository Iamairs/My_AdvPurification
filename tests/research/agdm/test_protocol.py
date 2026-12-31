import torch

from advpur.research.agdm.guidance import schedule
from advpur.research.agdm.intervention import intervention_policies
from advpur.research.agdm.levels import design
from advpur.research.agdm.ordinary import variants
from advpur.research.agdm.protocol import gate_controls, policies
from advpur.research.agdm.reference import aggregate
from advpur.research.agdm.reliability import assess, auc
from advpur.research.agdm.state_audit import mean_clipped_normal
from advpur.research.agdm.validation import select_scale


def test_stable_wrong_and_tied_rank():
    p = torch.tensor([[[1., 0.], [1., 0.], [.5, .5], [.5, .5]]])
    obs = aggregate(p, p)
    y = torch.tensor([0, 1, 0, 1])
    temp = dict(entropy=1, variance=1)
    record = assess(obs, y, temp)
    assert record["rank_auc"]["joint"] == .5
    assert record["wrong"]["joint"] == record["right"]["joint"]
    assert auc(torch.arange(4), y == 3) is None
    gate = gate_controls(obs, temp, "joint", 11)
    assert torch.equal(gate["random"].sort().values, obs.reliability("joint", temp).sort().values)
    torch.testing.assert_close(gate["matched"], gate["random"].mean().expand(4))


def test_ablations_are_paired():
    settings = {"sampling": dict(levels=70, t_gate=35, tau=7)}
    trial = policies(dict(constant=5, late=20, control="variance"), settings)
    assert trial["matched"] == trial["random"] == trial["variance"]
    assert trial["ordinary"] == trial["agdm"]
    assert trial["sar_both"].gate == "variance"
    total = sum(schedule(i+1, trial["multi_late"], settings["sampling"]) for i in range(70))
    assert abs(70*trial["multi_equal"].scale-total) < 1.e-7


def test_stress_group_is_not_used_to_select_scale():
    records = {s: dict(clean=dict(correct=10, rmse255=s), pgd=dict(correct=4, rmse255=s),
                       aux_pgd=dict(correct=s)) for s in (1, 5)}
    assert select_scale(records) == 1


def test_reference_swaps_do_not_change_the_sampler_or_scale():
    bank = intervention_policies(320, 20, "entropy")
    assert bank["high_observed"] == bank["high_oracle"]
    assert bank["high_soft"] == bank["high_soft_oracle"]
    assert bank["high_control"] == bank["high_random"] == bank["high_matched"]
    assert bank["high_current_only"].category == "current"
    assert not bank["high_current_only"].feature
    assert bank["late_control"].scale == bank["late"].scale


def test_ordinary_diagnostic_preserves_main_comparator():
    settings = {"sampling": dict(levels=70, t_gate=35, tau=7)}
    trial = policies(dict(constant=320, late=20, control="entropy"), settings)
    bank = variants(320)
    assert trial["adapted_ordinary"] == bank["both"]
    assert bank["class_only"] == trial["adapted_no_feature"]
    assert bank["feature_only"] == trial["adapted_no_class"]
    assert bank["soft_input"] == trial["adapted_ref_class"]


def test_conditional_mean_includes_rectification_at_both_bounds():
    mu = torch.linspace(0, 1, 21, dtype=torch.float64)
    sigma = .12
    actual = mean_clipped_normal(mu, sigma)
    torch.testing.assert_close(actual, 1-actual.flip(0))
    # Independent midpoint quadrature on the normal quantile function.
    p = (torch.arange(100000, dtype=torch.float64)+.5)/100000.
    expected = (mu+sigma*torch.special.ndtri(p[:, None])).clamp(0, 1).mean(0)
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-7)


def test_level_study_reuses_the_frozen_main_policies():
    config = dict(agdm=dict(sampling=dict(levels=70, t_gate=35, tau=7.)))
    selection = dict(constant=320, late=20, control="entropy")
    updated, bank = design(config, selection, 120)
    assert config["agdm"]["sampling"]["levels"] == 70
    assert updated["sampling"] == dict(levels=120, t_gate=60., tau=12.)
    original = policies(selection, config["agdm"])
    for key, p in bank.items():
        assert original[key] == p
