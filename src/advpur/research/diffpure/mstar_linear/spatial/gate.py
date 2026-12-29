"""Stage 0. Fit clean spatial targets, then ask whether they add to an input-only predictor."""
from __future__ import annotations

from collections import defaultdict

import torch

from ...reference_mechanism.image_measures import measures
from .. import first_controls, first_local
from . import evidence as ev, protocol as proto


@torch.no_grad()
def views(pur, x, fields, gain, device):
    result = []
    for z in fields:
        values = [ev.observe(pur, a.to(device), b.to(device), gain).cpu()
                  for a, b in zip(x.split(proto.BATCH), z.split(proto.BATCH), strict=True)]
        result.append(torch.cat(values))
    return result


def batches(x):
    for k in range(0, len(x), proto.BATCH):
        yield slice(k, k+proto.BATCH)


def fit_clean(train, observed, cal, cal_observed, device):
    locations = ev.locations(train)
    feats, target = [], []
    for s in batches(train):
        y = ev.gather(ev.structure(train[s].to(device)), locations[s]).cpu()
        for view in observed:
            feats.append(ev.gather(ev.descriptor(view[s].to(device)), locations[s]).cpu())
            target.append(y)
    regression = ev.ridge(torch.cat(feats), torch.cat(target))
    error = []
    for s in batches(cal):
        ref = ev.structure(cal[s].to(device))
        predictions = [ev.apply_map(ev.descriptor(v[s].to(device)), regression) for v in cal_observed]
        error.append(((predictions[0]+predictions[1])*.5-ref).square().mean((2, 3)).cpu())
    variance = torch.cat(error).double().mean(0).float().clamp_min(1.e-9)
    return dict(map=regression, variance=variance)


def design(x, views, calibration):
    base = ev.descriptor(x)
    maps, mean, trust = ev.predict(x, views, calibration)
    smooth = ev.structure(first_controls.blur(x, 2))-base[:, :ev.CHANNELS]
    return {"raw": base, "blur": torch.cat((base, smooth), 1), "self": torch.cat((base, maps), 1)}, mean, trust


def fit_paired(chips, observations, calibration, device):
    inputs, targets = defaultdict(list), []
    indices = ev.locations(chips.clean, seed=ev.FIT_SEED+2)
    for route, x in (("clean", chips.clean), ("pgd", chips.observed)):
        for s in batches(x):
            a = x[s].to(device)
            feats, _, _ = design(a, [v[s].to(device) for v in observations[route]], calibration)
            for key, features in feats.items():
                inputs[key].append(ev.gather(features, indices[s]).cpu())
            targets.append(ev.gather(chips.clean[s].to(device)-a, indices[s]).cpu())
    y = torch.cat(targets)
    return {name: ev.ridge(torch.cat(feats), y) for name, feats in inputs.items()}


def variants(x, own, other, calibration, fits):
    feats, direct, trust = design(x, own, calibration)
    maps = {k: x+ev.apply_map(v, fits[k]) for k, v in feats.items()}
    for name, donor in (("same_class", other), ("shuffled", [ev.shuffle(v) for v in own])):
        evidence = ev.predict(x, donor, calibration)[0]
        maps[name] = x+ev.apply_map(torch.cat((feats["raw"], evidence), 1), fits["self"])
        maps[name+"_matched"] = ev.match_change(maps[name], maps["self"], maps["raw"])
    return {k: a.clamp(0, 1) for k, a in dict(input=x, direct=direct[:, :1], **maps).items()}, trust


def score(chips, observations, calibration, fits, device):
    results = []
    for route, x in (("clean", chips.clean), ("pgd", chips.observed)):
        store = defaultdict(lambda: defaultdict(list))
        for s in batches(x):
            ref = chips.clean[s].to(device)
            truth = ev.structure(ref)
            current = x[s].to(device)
            own = [v[s].to(device) for v in observations[route]]
            other = [v[s].to(device) for v in observations[route+"_donor"]]
            estimates, trust = variants(current, own, other, calibration, fits)
            for name, output in estimates.items():
                err = ev.structure(output)-truth
                track = store[name]
                values = dict(**measures(output, ref), edge_rmse=first_local.rms(err[:, len(ev.SCALES):]),
                              gray_rmse=first_local.rms(err[:, :len(ev.SCALES)]),
                              extra_rms=first_local.rms(output-estimates["raw"]),
                              confidence=trust.mean((1, 2, 3)))
                for key, value in values.items():
                    track[key].append(value.cpu())
        records = {k: {m: torch.cat(v) for m, v in row.items()} for k, row in store.items()}
        for key, record in records.items():
            if any(not v.isfinite().all() or len(v) != len(chips) for v in record.values()):
                raise ValueError("Invalid structure metrics")
            row = dict(route=route, method=key, n=len(chips))
            for metric, values in record.items():
                row[metric] = float(values.double().mean())
            for metric in ("rmse", "edge_rmse"):
                row["self_better_"+metric] = int((records["self"][metric] < record[metric]).sum())
            results.append(row)
    return results


def passed(rows):
    pgd = {r["method"]: r for r in rows if r["route"] == "pgd"}
    return all(pgd["self"][m] < pgd[k][m] for k in ("raw", "same_class", "shuffled")
               for m in ("rmse", "edge_rmse"))


@torch.no_grad()
def run(pur, splits, identity, device):
    gain = identity["training_gain"]
    data = {}
    for key, chips in splits.items():
        data[key] = {}
        fields = proto.fields(chips.clean, key, device)
        for route, x in (("clean", chips.clean), ("pgd", chips.observed)):
            if key == "cal" and route == "pgd":
                continue
            data[key][route] = views(pur, x, fields, gain, device)
            if key == "dev":
                if not torch.equal(chips.labels.roll(10), chips.labels) or len(chips) < 20:
                    raise ValueError("Same-class control lost its alignment")
                data[key][route+"_donor"] = views(pur, x.roll(10, 0), fields, gain, device)
        print("observed", key, len(chips), flush=True)
    calibration = fit_clean(splits["train"].clean, data["train"]["clean"],
                            splits["cal"].clean, data["cal"]["clean"], device)
    fits = fit_paired(splits["train"], data["train"], calibration, device)
    rows = score(splits["dev"], data["dev"], calibration, fits, device)
    return rows, calibration, fits
