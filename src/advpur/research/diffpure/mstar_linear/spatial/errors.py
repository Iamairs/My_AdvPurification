"""Inspect errors on the same recovered chips. All quantities come from archived float-image scores."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json, file_hash
from .. import cross_read as cr, resources
from . import audit, evaluation as ev, protocol as proto, summary, symmetry


def split_error(before, after, gain, orthogonal):
    """Within each chip, the two components must recover its total squared error."""
    parallel2 = (before.double()*gain.double()).square()
    perpendicular2 = orthogonal.double().square()
    torch.testing.assert_close(parallel2+perpendicular2, after.double().square(), rtol=2.e-5, atol=1.e-5)
    return parallel2, perpendicular2


def describe(group, inputs, source, y, name):
    metric = group["metrics"][source]
    raw = inputs["metrics"][source]
    normal = inputs["metrics"]["clean"]
    indicators = summary.masks(metric, raw, normal, source, y)
    path = group["paths"][source, 20]
    par, perp = split_error(raw["rmse"], metric["rmse"], path["error_gain"], path["residual_rms"])
    improved = torch.stack([indicators["improved_"+k] for k in ev.QUALITY])
    others = torch.stack([normal[k] == y for k in cr.READERS if k != source]).all(0)
    others_before = torch.stack([raw[k] == y for k in cr.READERS if k != source]).all(0)
    scopes = dict(all_chips=torch.ones_like(y, dtype=torch.bool), recovered=indicators["recovered"],
                  still_wrong=indicators["eligible"] & ~indicators["recovered"])
    for key, mask in scopes.items():
        if not mask.any():
            continue
        def mean(v):
            return float(v[mask].double().mean())
        count = int(mask.sum())
        total = mean(par+perp)
        yield dict(source=source, method=name, subset=key, n=count,
                   eligible=int(indicators["eligible"][mask].sum()), recovered=int(indicators["recovered"][mask].sum()),
                   strict=int(indicators["strict"][mask].sum()),
                   **{k+"_better": int(indicators["improved_"+k][mask].sum()) for k in ev.QUALITY},
                   **{f"better_{i}_of_4": int((improved[:, mask].sum(0) == i).sum()) for i in range(5)},
                   worse_rmse=int((metric["rmse"][mask] > raw["rmse"][mask]).sum()),
                   all_others_clean=int(others[mask].sum()), all_others_input=int(others_before[mask].sum()),
                   all_others_final=int(indicators["others_all"][mask].sum()),
                   input_rmse=mean(raw["rmse"]), output_rmse=mean(metric["rmse"]), gain=mean(path["error_gain"]),
                   input_mse=mean(raw["rmse"].double().square()), output_mse=total,
                   parallel_mse=mean(par), perpendicular_mse=mean(perp),
                   perpendicular_fraction=mean(perp)/total if total else 0.)


def path_energy(group, inputs, source, step, name):
    """Decompose per-chip errors before averaging. The cross term may be negative."""
    target = group["paths"][source, step]
    clean = group["paths"]["clean", step]
    before = inputs["metrics"][source]["rmse"].double()
    parallel, residual = split_error(before, target["rmse"], target["error_gain"], target["residual_rms"])
    bias = clean["rmse"].double().square()-(before*target["bias_gain"].double()).square()
    paired = target["orthogonal"].double().square()
    cross = residual-bias-paired
    if (bias < -1.e-5).any() or (cross.abs() > 2*(bias.clamp_min(0)*paired).sqrt()+1.e-4).any():
        raise ValueError("Inconsistent perpendicular components")
    labels = torch.arange(len(before)) % 10
    def avg(v):
        return float(v.mean())
    return dict(method=name, source=source, step=step, n=len(labels),
                correct=int((target["predicted"] == labels).sum()), rmse=avg(target["rmse"].double()),
                output_mse=avg(target["rmse"].double().square()), parallel_mse=avg(parallel),
                perpendicular_mse=avg(residual), clean_perpendicular_mse=avg(bias),
                pair_perpendicular_mse=avg(paired), twice_inner_product=avg(cross))


def per_class(groups, sources, y, names):
    for s in sources:
        for name in ("input", "paired", "local", "direction", "joint"):
            scores = groups[name]["metrics"]
            pred = scores[s][s]
            raw = groups["input"]["metrics"]
            masks = summary.masks(scores[s], raw[s], raw["clean"], s, y)
            for label, category in enumerate(names):
                mask = y == label
                yield dict(source=s, method=name, category=category, n=int(mask.sum()),
                           clean_correct=int(((scores["clean"][s] == y) & mask).sum()),
                           predicted_as=int((pred == label).sum()), correct=int(((pred == y) & mask).sum()),
                           recovered=int((masks["recovered"] & mask).sum()), strict=int((masks["strict"] & mask).sum()),
                           improved=int((masks["improved"] & mask).sum()), rmse=float(scores[s]["rmse"][mask].double().mean()))


def interactions(groups, sources, y):
    """Descriptive difference of paired differences in the 2x2, not a comparison of training distributions."""
    draws = audit.indices(len(y))
    for source in sources:
        scores = {k: audit.independent(groups["input"], groups[k], source, y.numpy())
                  for k in ("paired", "local", "direction", "joint")}
        for metric in ("correct", "clean_lost", "all_correct", "others_all", "improved", "strict",
                       "rmse", "ssim", "error_gain", "residual_rms"):
            pp = scores["paired"][metric].dtype.kind == "b"
            values = {k: v[metric].astype(float)*(100 if pp else 1) for k, v in scores.items()}
            off = values["local"]-values["paired"]
            on = values["joint"]-values["direction"]
            yield dict(source=source, metric=metric, units="pp" if pp else "value", n=len(y),
                       local_no_direction=float(off.mean()), local_with_direction=float(on.mean()),
                       **audit.interval(on-off, draws))


def run(cfg, plan):
    report, groups = audit.read_cache(plan, cfg)
    order = report["protocol"]
    y = torch.arange(order["count"]) % 10
    sources = order["sources"][1:]
    stem = "symmetry_"+plan
    parents = {"main": report["tables"]}
    if (proto.RESULTS/(stem+".json")).exists():
        meta = resources.read_json(proto.RESULTS/(stem+".json"))
        path = proto.root(cfg)/(stem+".pt")
        if (meta["cache"] != file_hash(path) or meta["parent"] != report["tables"]
                or any(file_hash(proto.RESULTS/p) != h for p, h in meta["tables"].items())):
            raise ValueError("Different symmetry trial")
        cache = torch.load(path, map_location="cpu", weights_only=True)
        symmetry.audit_rows(cache, groups, order)
        groups["d4"] = cache["groups"]["d4"]
        parents["symmetry"] = meta["tables"]
    rows = [r for s in sources for name in ("paired", "local", "direction", "joint", "d4") if name in groups
            for r in describe(groups[name], groups["input"], s, y, name)]
    paths = [path_energy(groups[k], groups["input"], s, t, k) for s in sources
             for k in ("paired", "local", "direction", "joint") for t in ev.STEPS]
    classes = resources.read_json(proto.DOC.parent/"results"/"classifiers.json")["splits"]["train"]["classes"]
    tables = {}
    for prefix, values in (("errors", rows), ("energy", paths), ("classes", list(per_class(groups, sources, y, classes))),
                           ("interaction", list(interactions(groups, sources, y)))):
        path = proto.RESULTS/(prefix+"_"+plan+".csv")
        proto.save_csv(path, values)
        tables[path.name] = file_hash(path)
    atomic_json(proto.RESULTS/("errors_"+plan+".json"), dict(scope="post_hoc_decomposition_and_interaction",
                code=file_hash(__file__), parents=parents, tables=tables, count=len(rows),
                draws=audit.SAMPLES, seed=audit.BOOTSTRAP_SEED))
    for r in rows:
        if r["subset"] == "recovered":
            print(plan, r["source"], r["method"], r["n"], "recovered, RMSE better", r["rmse_better"],
                  "none better", r["better_0_of_4"], "strict", r["strict"],
                  "orthogonal %", round(100*r["perpendicular_fraction"], 1))
    return groups
