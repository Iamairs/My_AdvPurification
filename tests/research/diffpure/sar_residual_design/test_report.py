import numpy as np
import torch

from advpur.research.diffpure.sar_residual_design import report


def test_joint_recovery_uses_originally_correct_then_wrong():
    clean = np.array([True, True, True, True, False])
    raw = np.array([False, False, True, False, False])
    hit = np.array([True, True, True, False, True])
    pre = np.tile([7, .85, .90, .91], (5, 1))
    post = np.tile([6, .86, .92, .92], (5, 1))
    post[1, 2] = .90
    outcome = report.joint(clean, raw, hit, post, pre)
    assert outcome["eligible"].sum() == 3
    assert outcome["recovered"].sum() == 2
    assert outcome["joint_rmse"].sum() == 2
    assert outcome["joint_four"].sum() == 1
    assert report.percentage(0, 0) == ""


def test_paired_difference_resamples_originals_not_repeated_conditions():
    labels = np.array([0, 1, 0, 1])
    meta = dict(bootstrap_seed=8, bootstrap_draws=500)
    def comparison(n):
        def method(hits):
            return dict(hit=np.tile(np.array(hits, dtype=bool), (n, 1)), quality=np.ones((n, 4, 4)))
        out = dict(Q=method([1, 1, 1, 0]), S=method([1, 0, 1, 1]))
        return report.differences(out, "Q", "S", list(range(n)), list(range(4)), labels, meta)

    single = comparison(1)
    repeated = comparison(12)
    assert single["gain"] == single["loss"] == 1
    assert repeated["gain"] == repeated["loss"] == 12
    assert single["acc_pp_difference"] == repeated["acc_pp_difference"] == 0
    assert single["acc_pp_low"] == repeated["acc_pp_low"] < 0
    assert single["acc_pp_high"] == repeated["acc_pp_high"] > 0


def test_source_following_and_rule_direction():
    labels = np.array([0, 1, 2])
    def route(pred):
        return dict(images={"input": dict(pred=torch.tensor(pred),
                                      quality=torch.ones(3, 4), change=torch.zeros(3))})

    correct = [[0] * 4, [1] * 4, [2] * 4]
    data = {"clean": route(correct), "vit_tiny_patch16/pgd_8_255": route(
            [[0, 2, 0, 0], [1, 1, 1, 1], [2, 0, 2, 2]]),
            "resnet18/pgd_8_255": route([[0, 0, 0, 0], [2, 1, 1, 1], [2, 2, 2, 2]])}
    inputs = report.collect(data, labels, list(data)[1:])["input"]
    assert inputs["hit"].tolist() == [[False, True, False], [True, False, True]]
    ref = dict(rmse=20, ssim=.5)
    goals = dict(accuracy_difference_pp=-2.0, rmse_reduction=.2, ssim_difference=.0)
    assert report.pass_rule(-1.99, 16, .51, ref, goals)
    assert not report.pass_rule(-2, 16, .51, ref, goals)
    assert not report.pass_rule(-1, 16.1, .51, ref, goals)
    assert not report.pass_rule(-1, 16, .50, ref, goals)


def test_clean_recovery_recomputes_denominators_per_chip():
    labels = np.zeros(3, dtype=int)
    meta = dict(bootstrap_seed=1, bootstrap_draws=200)
    clean = {"input": dict(pred=torch.tensor([[0, 0], [0, 1], [1, 1]])),
             "S": dict(pred=torch.tensor([[0, 1], [1, 0], [0, 0]])),
             "Q": dict(pred=torch.tensor([[0, 0], [0, 1], [1, 0]]))}
    table = report.clean_differences({"clean": {"images": clean}}, labels, meta)
    assert [(r["n"], r["Q"], r["S"]) for r in table] == [(6, 4, 4), (3, 0, 2), (3, 1, 3)]
    assert table[1]["valid_draws"] < 200 and table[2]["valid_draws"] < 200


def test_same_reader_estimate_does_not_count_other_sources_as_targeted():
    labels = np.zeros(3, dtype=int)
    meta = dict(bootstrap_seed=2, bootstrap_draws=100)
    routes = [k + "/fgsm_8_255" for k in report.cohort.READERS]
    outputs = {"S": dict(pred=np.zeros((4, 3, 4), dtype=int)),
               "Q": dict(pred=np.repeat(np.eye(4, dtype=int)[:, None], 3, 1))}
    table = {"same_reader": []}
    report.compare_readers(meta, outputs, routes, labels, 8, table)
    for row in table["same_reader"]:
        assert row["targeted_n"] == 3 and row["other_n"] == 9
        assert row["targeted_delta"] == -100 and row["other_delta"] == 0 and row["gap"] == -100
