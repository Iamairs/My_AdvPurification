"""The archived diagnostics and validation choice must be verifiable without any model."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from advpur.common.artifacts import json_hash


def checker():
    path = Path(__file__).resolve().parents[3]/"scripts/research/mimicdiffusion/check_tables.py"
    spec = importlib.util.spec_from_file_location("mimic_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selection():
    data = dict(prior="model", sha256="reader", manifest="manifest", ids=["test/1"])
    ratios = [2.**e for e in range(-3, 4)]
    labels = list(range(10))*10
    identity = dict(ids=["val/"+str(i) for i in range(100)], prior="model", reader="reader",
                    manifest="manifest", reference_batch=16, seed=71035, labels=labels, ratios=ratios)
    rows = []
    for v in ratios:
        score = 92 if v in [.5, 2] else 91
        rmse = 12 if v == .5 else 13
        preds = labels[:score] + [(k+1)%10 for k in labels[score:]]
        rows.append(dict(n=100, multiplier=v, rho=3000*v, predictions=preds, errors=[rmse]*100,
                         rmse=rmse, correct=score))
    record = dict(identity=identity, rows=rows, selected=.5)
    methods = dict(public={"spec": {"rho": 3000}},
                   calibrated={"spec": {"rho": 1500}, "extra": {"selection": json_hash(record)}})
    return data, {"ids": ["val/other"]}, record, methods


def test_selection_independent_recalculation():
    check = checker().check_selection
    data, audit, record, methods = selection()
    check(data, audit, record, methods)
    with pytest.raises(ValueError, match="overlap"):
        check(data, {"ids":["val/0"]}, record, methods)
    for field, new in (("selected", 2.), ("selected", 1.)):
        other = dict(record, **{field:new})
        with pytest.raises(ValueError, match="choice"):
            check(data, audit, other, methods)
    bad = deepcopy(record)
    bad["rows"][0]["correct"] += 1
    with pytest.raises(ValueError, match="predictions"):
        check(data, audit, bad, methods)
    methods["calibrated"]["spec"]["rho"] = 6000
    with pytest.raises(ValueError, match="choice"):
        check(data, audit, record, methods)


def test_duplicate_row_rejected():
    with pytest.raises(ValueError, match="duplicated"):
        checker().exact([{"key":"a"}, {"key":"a"}], ("key",), [("a",)])


@pytest.mark.parametrize("ds", ["mstar", "cifar10"])
def test_archived_public_data(ds):
    mod = checker()
    path = mod.DOC / ds
    methods = json.loads((path/"methods.json").read_text(encoding="utf-8"))
    mod.run(path, complete="spatial" in methods and (path/"selection.json").exists())
