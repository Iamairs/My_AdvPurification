"""Synthetic audit cases for the calibration, outcome denominators and frozen selection."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from advpur.research.diffpure.trajectory_bridge import semantic


ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT/"scripts/research/diffpure/trajectory_bridge"


def module(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER/f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = module("pair_tables")
with patch.dict(sys.modules, {"pair_tables": pt, "score": SimpleNamespace(),
                             "experiment": SimpleNamespace(s=None, DOC=None, TEMP=None, semantic=semantic)}):
    choose = module("choose")
    audit = module("audit")
    margin = module("margin_check")
    ct = module("contrasts")
    with patch.dict(sys.modules, {"contrasts": ct}):
        extra = module("secondary")
        mech = module("mechanism")
        restoration = module("restoration")


def test_registered_main_requires_every_model_route_and_method():
    plan = {"groups": {
        "prior_180": {"main": dict(methods=["plain", "fit"], late=False), "transfer": None},
        "roll75_40": {"main": dict(methods=["plain"], late=True),
                      "transfer": dict(methods=["plain"], late=False)},
    }}
    rows = {(name, rt, method) for rt in ct.PRIMARY
            for name, extra in (("prior_180_single", "fit"), ("roll75_40", "late"))
            for method in ("raw", "plain", extra)}
    rows.update(("roll75_40", reader+"8_"+attack, m) for reader in ct.EXTERNAL
                for attack in ("pgd", "autoattack") for m in ("raw", "plain"))
    with (patch.dict(sys.modules, {"contrasts": ct, "choose": choose}),
          patch.object(choose, "plan", return_value=(plan, [])), patch.object(pt, "read", return_value=plan)):
        audit.check_registered("test", rows)
        for missing in (("roll75_40", "clean", "late"), ("roll75_40", "swin8_pgd", "raw")):
            with pytest.raises(ValueError, match="Missing or unregistered"):
                audit.check_registered("test", rows-{missing})


def test_small_panel_is_stratified_and_retains_original_batch_layout():
    ex = SimpleNamespace(s=None, DOC=Path("."), TEMP=None, DEVICE="cpu", BATCH=10,
                         panels=SimpleNamespace(VIEWS=()), PRIMARY=())
    with patch.dict(sys.modules, {"experiment": ex, "evaluate": SimpleNamespace(), "pair_tables": pt,
                                  "contrasts": ct, "structure_control": SimpleNamespace(),
                                  "single_path": SimpleNamespace()}):
        pilot = module("pilot_panel")
    y = np.repeat(np.arange(10), 30).tolist()
    ids = [f"class{label}/sample{i}" for i, label in enumerate(y)]
    selected = pilot.select_batches(ids, y)
    assert len(set(selected)) == len(selected) == 100
    assert selected == pilot.select_batches(ids, y)
    for label in range(10):
        group = selected[label*10:(label+1)*10]
        assert group[0] % 10 == 0 and group == list(range(group[0], group[0]+10))
        assert {y[i] for i in group} == {label}
    with pytest.raises(ValueError, match="aligned"):
        pilot.select_batches(ids[:-25], y[:-25])


def test_image_projection_separates_orthogonal_edits_and_skips_identical_inputs():
    # The first edit removes half of a 2-gray residual, then adds a perpendicular 3-gray error.
    values = restoration.geometry([2., 0.], [np.sqrt(10.), 4.], [np.sqrt(10.), 4.])
    assert values["n"] == 1
    assert values["projected"] == .5 and values["toward_but_worse"] == 1
    assert values["residual_parallel"] == 1 and values["introduced_orthogonal"] == 9
    assert values["out_mse"] == 10
    with pytest.raises(ValueError):
        restoration.geometry([1.], [5.], [1.])


def test_same_image_requires_joint_recovery_without_other_or_clean_losses():
    labels = np.zeros(4)
    raw = dict(label=labels, **{k: np.ones(4) for k in pt.KEYS})
    for name in pt.READERS:
        raw[name+"_orig"] = labels
        raw[name+"_cos"] = labels
        raw[name] = np.ones(4) if name in ("res", "mob", "vit") else labels
    raw["vit"][-1] = 0
    out = {k: v.copy() for k, v in raw.items()}
    for k in pt.KEYS:
        out[k] += .2 if k == "ssim" else -.2
    for name in pt.READERS:
        out[name] *= 0
        out[name+"_cos"] += .5
    out["swin"][0] = 1
    now = pt.measures(out, raw)
    clean = {name: dict(lost=np.zeros(4, dtype=bool)) for name in pt.READERS}
    clean["mob"]["lost"][1] = True
    w = ct.boot_counts(labels, reps=50)
    row = restoration.same_image(now, clean, np.array([True, False, True, False]), w)
    assert row["joint_damaged"] == row["joint_strict"] == 3
    assert row["joint_without_new_error"] == 2 and row["also_preserves_clean"] == 1
    assert row["ext_exposures"] == 16 and row["ext_gained"] == 7 and row["ext_lost"] == 1
    assert row["image_vs_ref_delta_pp"] == 50 and row["external_vs_input_delta_pp"] == 37.5


def test_distinct_image_error_and_perturbation_response_include_interaction():
    # The common clean estimate and residual can partially cancel.
    a = np.array([[3., 4.], [1., -2.]])
    d = np.array([[-1., -2.], [2., 1.]])
    def rms(x):
        return np.sqrt(np.mean(x*x, axis=1))
    result = mech.decompose(rms(a), rms(a+d), rms(d))
    np.testing.assert_allclose(result["interaction"], 2*(a*d).mean(1), atol=1e-12)
    with pytest.raises(ValueError):
        mech.decompose(rms(a), rms(a+d), -rms(d))


def test_cosine_of_individual_responses_from_their_rms_and_average():
    np.testing.assert_allclose(mech.sign_alignment([1., 2., 1.], [1., 1., 1.], [0., 1.5, np.sqrt(.5)]),
                               [-1., 1., 0.], atol=1e-12)
    with pytest.raises(ValueError):
        mech.sign_alignment([1.], [1.], [1.1])


def test_external_interval_resamples_one_chip_once_across_correlated_sources():
    a = np.array([[100.], [0.], [0.], [100.]])
    # Even though the individual differences vary, their per-chip average is constant.
    combined = extra.aggregate([a, a, 100-a, 100-a])
    assert combined.shape == (4, 1)
    weights = ct.boot_counts(np.array([1, 1, 2, 2]), reps=100)
    assert np.allclose(weights[:, :2].sum(1), .5)
    estimate = ct.paired(combined, 0*combined, weights, ["accuracy"])[0]
    assert estimate["low"] == estimate["high"] == estimate["delta"] == 50.
    with pytest.raises(ValueError):
        extra.aggregate([a, a, a])


def test_no_reverse_contrasts_pair_the_same_model_and_loss():
    tag = "direct75_20"
    variants = ["raw", "plain", *extra.MATCH, *["input_"+m for m in extra.MATCH]]
    pairs = list(extra.comparisons("detail", {tag: dict.fromkeys(variants)}))
    bypass = [(a, b) for a, b in pairs if b[1].startswith("input_")]
    assert len(bypass) == 4
    for (model, left), (other, right) in bypass:
        assert model == other == tag
        assert right == "input_"+left


def test_tolerance_is_sufficient_for_top1_only_with_separation():
    # The first winner beats all competitors by more than their combined widths.
    # The second winner is allowed to lose. At exact equality a tie is possible.
    ref = torch.tensor([[5., 2., 1.], [1., 2., 1.], [1., 1., 3.]])
    tau = torch.tensor([.5, 1., 1.])
    assert margin.separation(ref, tau).tolist() == [True, False, False]
    edited = torch.tensor([[5., 2., 1.], [1.5, 1., 1.5], [1., 1., 3.]])
    y = torch.tensor([0, 1, 0])
    indicators, _, excess = margin.per_image(y, {"plain": ref, "after": edited}, ref, tau, "after")
    assert (excess <= 0).all()
    assert indicators["missed_inside"].tolist() == [False, True, False]
    assert indicators["missed_outside"].sum() == 0
    assert torch.equal(margin.separation(ref, tau), margin.separation(ref+15, tau))


def test_tolerance_separates_edit_failure_and_reference_failure():
    y = torch.tensor([0, 0, 0, 0])
    ref = torch.tensor([[3., 1.], [1., 3.], [1., 3.], [1., 3.]])
    plain = torch.tensor([[1., 3.], [3., 1.], [3., 1.], [1., 3.]])
    after = torch.tensor([[1., 3.], [1., 3.], [3., 1.], [1., 3.]])
    ind, _, _ = margin.per_image(y, {"plain": plain, "new": after}, ref, torch.ones(2)*.1, "new")
    assert ind["missed_outside"].sum() == 1 and ind["missed_inside"].sum() == 0
    assert ind["resisted"].sum() == ind["spoiled"].sum() == 1
    assert ind["vulnerable"].sum() == 2 and ind["kept_wrong"].sum() == 1


def test_reference_mistakes_are_not_confused_with_net_change():
    plain = dict(label=np.zeros(6), res=np.array([0, 0, 1, 1, 0, 1]))
    image = dict(ref=np.array([1, 1, 1, 0, 0, 0]), res=np.array([1, 0, 0, 0, 1, 1]), edit=np.arange(6))
    result = pt.complement(image, plain)
    assert result["wrong_ref_base_right"] == 2 and result["kept"] == result["spoiled"] == 1
    assert result["corrected_both_wrong"] == 1 and result["corrected"] == 1
    assert result["gain_over_ref"] == result["loss_vs_ref"] == 2
    assert result["net_vs_ref"] == 0


def test_strict_counts_only_damaged_chips_with_all_five_and_cosine():
    before = dict(label=np.zeros(5), **{k: np.ones(5) for k in pt.KEYS})
    for r in pt.READERS:
        before[r] = np.array([0, 1, 1, 1, 1])
        before[r+"_orig"] = np.array([0, 1, 0, 0, 0])
        before[r+"_cos"] = np.zeros(5)
    after = {k: v.copy() for k, v in before.items()}
    for key in pt.KEYS:
        after[key] += .2 if key == "ssim" else -.2
    after["stable_rmse"][2] = 1.
    for r in pt.READERS:
        after[r] *= 0
        after[r+"_cos"][:] = [1, 1, 1, 0, 1]
    result = pt.measures(after, before)
    assert pt.yes(result["ext2_damaged"]) == pt.yes(result["ext2_repaired"]) == 3
    assert pt.yes(result["ext2_strict"]) == 1
    assert result["res"]["strict"].tolist() == [False, False, False, False, True]
    gates = restoration.breakdown(after, before, "res")
    assert gates["repaired"] == 3 and gates["cosine"] == 2 and gates["strict"] == 1
    assert gates["only_miss_stable_rmse"] == 1 and gates["passes_5"] == 1


@pytest.mark.parametrize("passed", [True, False])
def test_selection_prefers_strict_only_after_matching_recognition(passed):
    rows, readers = [], []
    for route in ("pgd", "old", "clean"):
        rows.append(dict(model="prior_180_single", route=route, method="fit", res=235, other=235, n=253))
        for level in choose.LEVELS:
            for method in choose.METHODS:
                name = f"roll75_{level}"
                hits = {20: 175, 40: 235 if passed else 220, 120: 236 if passed else 230}[level]
                rows.append(dict(model=name, route=route, method=method, res=hits, other=hits, n=253))
                for reader in ("res", "other"):
                    readers.append(dict(model=name, route=route, method=method, reader=reader, strict=120-level))
    first = choose.rank(rows, readers)[0]
    assert bool(first["eligible"]) == passed
    assert first["level"] == (40 if passed else 120)
