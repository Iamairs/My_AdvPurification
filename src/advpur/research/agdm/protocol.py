"""Fixed attack cohort, policies and paired study design. No test-time fitting."""
from __future__ import annotations

from dataclasses import replace

import torch

from ...common.artifacts import json_hash
from ..diffpure.mstar_linear import specialist
from ..diffpure.mstar_linear.cross_attack import protocol as cp
from .guidance import Policy, schedule
from .resources import res


def test_cohort(cfg):
    expected = res.read_json(cp.TABLES/"protocol.json")
    test, archive, earlier = cp.cohort(cfg)
    if (len(test) != 200 or expected["test_ids"] != json_hash(test.ids)
            or expected["clean"] != res.tensor_digest([test.clean, test.labels])
            or set(test.ids).intersection(earlier.ids)
            or not torch.equal(test.labels, torch.arange(10).repeat(20))):
        raise ValueError("Expected the registered balanced sample of 200")
    inputs = {"clean": test.clean}
    scores, meta = {}, {}
    for key in cfg["agdm"]["fixed"]["attacks"]:
        name = key.split("_")[0]
        x, pred, route = cp.fetch(archive, test, "resnet18", key, res.READER)
        original = expected["groups"]["resnet18/"+key]
        if (any(original[k] != v for k, v in route.items()) or (x-test.clean).abs().max() > 8/255+2e-6
                or x.min() < 0 or x.max() > 1 or not x.isfinite().all()):
            raise ValueError(f"Mismatched test input or attack budget: {name}")
        inputs[name], scores[name], meta[name] = x, pred, route
    return test, inputs, scores, meta


def readers(cfg, data, device):
    expected = res.read_json(cp.TABLES/"protocol.json")["readers"]
    reader, _ = res.frozen_reader(cfg, data, device)
    result = {"resnet18": reader}
    for key in cfg["agdm"]["fixed"]["independent"]:
        result[key], info = specialist.classifier_for(key, data["train"].fingerprint, device)
        if expected[key] != info["sha256"]:
            raise ValueError("Unverified independent classifier")
    if set(result) != set(expected) or res.READER != expected["resnet18"]:
        raise ValueError("Missing readers")
    return result, expected


def policies(selection, settings):
    """Preserve both the nominal and the validation-adapted AGDM strengths."""
    s, peak, control = selection["constant"], selection["late"], selection["control"]
    main = Policy(scale=peak, multi=True, late=True)
    chosen = replace(main, gate=control)
    policies = {
        "ddpm": Policy(scale=0),
        "agdm": Policy(),
        "no_class": Policy(category="none"),
        "no_feature": Policy(feature=False),
        "ordinary": Policy(),
        "fixed_ref_class": Policy(category="reference"),
    }
    if s != 1:
        policies.update(adapted=Policy(scale=s), adapted_no_class=Policy(scale=s, category="none"),
                        adapted_no_feature=Policy(scale=s, feature=False),
                        adapted_ordinary=Policy(scale=s), adapted_ref_class=Policy(scale=s, category="reference"))
    # Match the late schedule's total nominal coefficient and also its peak.
    count = settings["sampling"]["levels"]
    equivalent = sum(schedule(i+1, main, settings["sampling"]) for i in range(count))/count
    policies.update(single_late=replace(main, multi=False), multi_flat=replace(main, late=False),
                    multi_equal=replace(main, late=False, scale=equivalent),
                    multi_late=main, entropy=replace(main, gate="entropy"),
                    variance=replace(main, gate="variance"), joint=replace(main, gate="joint"),
                    maxp=replace(main, gate="maxp"), maxp_one=replace(main, gate="maxp", multi=False),
                    random=chosen, matched=chosen,
                    sar_contrast=replace(chosen, sar="contrast"), sar_edge=replace(chosen, sar="edge"),
                    sar_both=replace(chosen, sar="both"))
    # A separate amplitude stress test, specified after observing a five-way
    # accuracy tie on validation. Never included in validation model selection.
    if peak != s:
        high = replace(main, scale=s)
        policies.update(stress_flat=replace(high, late=False), stress_late=high,
                        stress_selected=replace(high, gate=control), stress_joint=replace(high, gate="joint"),
                        stress_random=replace(high, gate=control), stress_matched=replace(high, gate=control))
        if control == "joint":
            del policies["stress_joint"]
    return policies


def gate_controls(o, temperature, control, seed):
    """Shuffled and constant controls only. The actual policy is always per image."""
    r = o.reliability(control, temperature)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(r), generator=gen)
    return {"random": r[idx], "matched": torch.full_like(r, float(r.double().mean()))}
