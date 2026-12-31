import csv

import numpy as np
import torch

from advpur.research.agdm.fixed import auxiliary_columns
from advpur.research.agdm.reference import aggregate
from advpur.research.agdm.report import bootstrap_indices, difference, paired
from advpur.common.artifacts import atomic_json
from advpur.research.agdm import report


def test_gate_columns_do_not_require_labels():
    p = torch.tensor([[[.8, .2], [.4, .6]], [[.7, .3], [.6, .4]]])
    o = aggregate(p, p)
    t = dict(entropy=.3, variance=.01)
    rows = auxiliary_columns(o, o, t)
    assert rows["multi"] == [0, 0]
    assert o.reliability("maxp", t).tolist() == rows["multi_confidence"]
    torch.testing.assert_close(torch.tensor(rows["gate_joint"]),
                               torch.tensor(rows["gate_variance"])*torch.tensor(rows["gate_entropy"]))


def test_paired_diagnostics_exclude_unrelated_flips():
    y = np.arange(20)%10
    pred, anchor, ref = (y.copy() for _ in range(3))
    pred[[1, 5, 8]] = [4, 6, 0]
    ref[[1, 4, 5, 8]] = [4, 0, 3, 1]
    anchor[[3, 4, 8]] = [1, 1, 1]
    point = paired(y, pred, anchor, ref)
    assert point["flipped"] == 5 and point["corrected"] == point["damaged"] == 2
    assert point["followed_wrong"] == 1 and point["damaged_wrong"] == 2
    assert point["corrected_wrong"] == point["corrected_right"] == 1
    assert point["wrong_ref_at_risk"] == 2 and point["delta_pp"] == 0
    assert np.all(bootstrap_indices(20)%10 == y)
    assert difference(np.zeros(20)) == dict(lo95=0., hi95=0., delta_pp=0.)


def test_reference_variance_and_variance_control_can_coexist(tmp_path, monkeypatch):
    out = tmp_path/"tables"
    monkeypatch.setattr(report, "RECORDS", out)
    monkeypatch.setattr(report, "folder", lambda cfg: tmp_path)
    root = tmp_path/"fixed_0"
    y = (np.arange(200)%10).tolist()
    atomic_json(root/"protocol.json", dict(y=y, policies=dict(ddpm={}, variance=dict(multi=True)),
                                          selection=dict(control="variance"), diffpure=[]))
    for name in report.SOURCES:
        atomic_json(root/name/"reference.json", dict(rows=dict(single=y, multi=y, variance=[.001]*200),
                                                     single_stats={}, stats={}))
        z = {k: y for k in (*report.READERS, "auxiliary", *report.FIDELITY, "class_margin")}
        for method in ("input", "ddpm", "variance"):
            atomic_json(root/name/(method+".json"), dict(rows=z))
    assert len(report.summarize({})) == 12
    with (out/"predictions.csv").open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert row["ref_variance"] == "0.001" and row["variance"] == "0"


def test_repeats_resample_chips_after_grouping_seeds_and_sources(tmp_path, monkeypatch):
    out = tmp_path/"tables"
    monkeypatch.setattr(report, "RECORDS", out)
    monkeypatch.setattr(report, "folder", lambda cfg: tmp_path)
    truth = (np.arange(20)%10).tolist()
    for seed in range(2):
        root = tmp_path/f"fixed_{seed}"
        atomic_json(root/"protocol.json", dict(y=truth, seed=seed, obs_seed=50+seed, test_ids="study",
                                              readers={}, native={}, selection={}, temperature={}, policies={}))
        for source in report.SOURCES:
            atomic_json(root/source/"reference.json", dict(rows=dict(multi=truth)))
            for name in ("ddpm", "entropy"):
                labels = list(truth)
                if name == "entropy":
                    labels[seed] = 9
                atomic_json(root/source/(name+".json"), dict(rows={k: labels for k in report.READERS}))
    report.repeats({}, indices=[0, 1], methods=["ddpm", "entropy"])
    with (out/"field_differences.csv").open(encoding="utf-8") as f:
        avg = next(r for r in csv.DictReader(f) if r["source"] == "attack_mean")
    assert int(avg["n"]) == 20 and int(avg["losses"]) == 6 and float(avg["delta_pp"]) == -5.
