"""Assess orientation-sensitive errors with matched noise and exact D4 image transforms."""
from __future__ import annotations

from collections import defaultdict
import time

import torch

from .....common.artifacts import atomic_json, file_hash
from .. import cross_read as cr, first_local, resources, validation
from . import audit, evaluation as ev, feasible, fit, gate, protocol as proto, reverse as rev, summary

VIEWS = {"axes": (0, 2, 4, 6), "rotations": (0, 1, 2, 3), "d4": tuple(range(8))}
METHODS = ("input", "joint", *VIEWS)


def transform(x, i, *, inverse=False):
    """Reflect first and rotate second. Inversion undoes the operations in reverse order."""
    if i not in range(8) or x.ndim < 2 or x.shape[-2] != x.shape[-1]:
        raise ValueError("Expected a square grid and a valid D4 member")
    k = i % 4
    if inverse:
        y = x.rot90(-k, (-2, -1)) if k else x
        return (y.flip(-1) if i >= 4 else y).contiguous()
    y = x.flip(-1) if i >= 4 else x
    return (y.rot90(k, (-2, -1)) if k else y).contiguous()


def aligned(render, x, field, references):
    """Always restore image axes before scoring. No new random draw for a change of frame."""
    if len(references) != 2 or any(v.shape != x.shape for v in (field, *references)):
        raise ValueError("All three random fields must match the same input grid")
    images = []
    for i in range(8):
        view = render(transform(x, i), transform(field, i), [transform(v, i) for v in references])
        images.append(transform(view, i, inverse=True))
    return torch.stack(images)


def reduce_views(x, views):
    if views.shape != (8, *x.shape):
        raise ValueError("Expected eight aligned images per chip")
    return dict(input=x, joint=views[0], **{k: views[list(group)].mean(0) for k, group in VIEWS.items()})


def decompose(views, target):
    """Per-chip MSE of the individual estimates equals MSE of the mean plus within-view variance."""
    if views.ndim != 5 or views.shape[1:] != target.shape or not len(views):
        raise ValueError("Incompatible aligned predictions")
    e = (views.double()-target.double())*255
    shared = e.mean(0)
    total = e.square().mean((0, 2, 3, 4))
    left = shared.square().mean((1, 2, 3))
    variance = (e-shared).square().mean((0, 2, 3, 4))
    torch.testing.assert_close(total, left+variance, atol=1.e-9, rtol=1.e-10)
    return dict(member_mse=total, mean_mse=left, cancelled_mse=variance)


@torch.no_grad()
def measure(bundle, update, device):
    chips = bundle["chips"]
    board = rev.Schedule(bundle["pur"].process, rev.LEVEL)
    sample = validation.example_indices(chips)
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    paths = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    thumbs = defaultdict(lambda: defaultdict(list))
    by_view = defaultdict(lambda: defaultdict(list))
    start = time.monotonic()

    def render(x, field, references):
        return ev.render(bundle["pur"], board, update, "joint", x, field, references,
                         bundle["calibration"], bundle["gain"])[20]

    if next(iter(bundle["sources"])) != "clean":
        raise ValueError("Clean reference must be processed first")
    for sl in gate.batches(chips.clean):
        target = chips.clean[sl].to(device)
        field = bundle["field"][sl].to(device)
        refs = [z[sl].to(device) for z in bundle["references"]]
        ids = [i-sl.start for i in sample if sl.start <= i < sl.stop]
        for source, values in bundle["sources"].items():
            x = values[sl].to(device)
            members = aligned(render, x, field, refs)
            outputs = reduce_views(x, members)
            if source == "clean":
                standard = outputs
            reader = bundle["readers"][cr.RESNET if source == "clean" else source]
            for i, member in enumerate(members):
                by_view[source, i]["pred"].append(validation.predictions(reader, member).cpu())
                by_view[source, i]["rmse"].append(first_local.rms(member-target).cpu())
            for name, result in outputs.items():
                scores = ev.score_images(result, target, bundle["readers"])
                scores["change"] = first_local.rms(result-x)
                if name in VIEWS:
                    scores.update(decompose(members[list(VIEWS[name])], target))
                    torch.testing.assert_close(scores["mean_mse"].sqrt(), scores["rmse"].double(),
                                               rtol=1.e-5, atol=1.e-5)
                for k, v in scores.items():
                    metrics[name][source][k].append(v.cpu())
                if source != "clean":
                    for k, v in ev.direction(standard[name], result, x-target, target).items():
                        paths[name][source, 20][k].append(v.cpu())
                if ids:
                    thumbs[name][source].append((result[ids]*255).round().byte().cpu())
        print(bundle["order"]["name"], min(sl.stop, len(chips)), "/", len(chips),
              round(time.monotonic()-start, 1), "s", flush=True)
    results = {name: dict(metrics={s: ev.combine(m) for s, m in scores.items()},
                          paths={k: ev.combine(v) for k, v in paths[name].items()},
                          sample=sample, images=ev.combine(thumbs[name])) for name, scores in metrics.items()}
    return dict(groups=results, by_view={k: ev.combine(v) for k, v in by_view.items()})


def passed(rows):
    scores = {r["method"]: r for r in rows if r["source"] == cr.RESNET}
    full, single = scores["d4"], scores["joint"]
    return full["strict"] > single["strict"] and full["rmse"] < single["rmse"]


def audit_rows(cache, earlier, order):
    n = order["count"]
    y = torch.arange(n) % 10
    groups = cache["groups"]
    if tuple(groups) != METHODS or n % 10 or n < 10:
        raise ValueError("Missing methods or invalid sample size")
    draws = audit.indices(n)
    rows, members, diffs, predictions = [], [], [], {}
    for source in order["sources"]:
        reader = cr.RESNET if source == "clean" else source
        for name in ("input", "joint"):
            feasible.check(earlier[name]["metrics"][source], groups[name]["metrics"][source])
        decisions = predictions[source] = {}
        scores = {}
        for name, group in groups.items():
            metrics = group["metrics"][source]
            if any(v.shape != (n,) or not v.isfinite().all() for v in metrics.values()):
                raise ValueError("Invalid metrics")
            row, masks = summary.summarize(group, groups["input"], name, source, y)
            alt = scores[name] = audit.independent(groups["input"], group, source, y.numpy())
            for key, v in alt.items():
                estimate = v.sum() if v.dtype.kind == "b" else v.astype(float).mean()
                if abs(row[key]-estimate) > 1.e-7:
                    raise ValueError(f"Inconsistent {source}/{name}/{key}")
            for key in ("member_mse", "mean_mse", "cancelled_mse"):
                row[key] = float(metrics[key].mean()) if name in VIEWS else ""
            rows.append(row)
            decisions[name] = {k: "".join(map(str, metrics[k].tolist())) for k in cr.READERS}
            decisions[name].update({k: "".join(map(str, masks[k].int().tolist())) for k in ("strict", "improved")})
        for i in range(8):
            record = cache["by_view"][source, i]
            if i == 0 and not torch.equal(record["pred"], groups["joint"]["metrics"][source][reader]):
                raise ValueError("Single view is not the original orientation")
            members.append(dict(source=source, view=i, reflected=int(i >= 4), rotation_deg=i%4*90, n=n,
                                correct=int((record["pred"] == y).sum()), rmse=float(record["rmse"].double().mean())))
        for name, ids in VIEWS.items():
            metrics = groups[name]["metrics"][source]
            per_view = torch.stack([cache["by_view"][source, i]["rmse"] for i in ids])
            torch.testing.assert_close(per_view.double().square().mean(0), metrics["member_mse"], rtol=1.e-5, atol=1.e-5)
            torch.testing.assert_close(metrics["mean_mse"]+metrics["cancelled_mse"], metrics["member_mse"])
            torch.testing.assert_close(metrics["rmse"].double().square(), metrics["mean_mse"], rtol=1.e-5, atol=1.e-5)
            for key in ("correct", "strict", "improved", "clean_lost", "all_correct", *ev.QUALITY,
                        "error_gain", "residual_rms"):
                if key not in scores[name]:
                    continue
                a, b = scores["joint"][key], scores[name][key]
                diff = b.astype(float)-a.astype(float)
                pp = a.dtype.kind == "b"
                diffs.append(dict(source=source, first="joint", second=name, metric=key, units="pp" if pp else "value",
                                  **audit.interval(diff*(100 if pp else 1), draws)))
    return rows, members, diffs, predictions

def run(cfg, plan, device, arithmetic, *, recount=False):
    base, earlier = audit.read_cache(plan, cfg)
    order = base["protocol"]
    code = proto.source_hashes(__file__, audit.__file__, feasible.__file__)
    if plan == "test":
        dev = resources.read_json(proto.RESULTS/"symmetry_dev.json")
        if (not dev["passed"] or dev["code"] != code or dev["parent"] != summary.verify("dev")["tables"]
                or any(file_hash(proto.RESULTS/p) != h for p, h in dev["tables"].items())):
            raise ValueError("The prespecified development comparison did not pass")
    stem = "symmetry_"+plan
    cache_path = proto.root(cfg)/(stem+".pt")
    meta_path = cache_path.with_suffix(".json")
    if not recount and not meta_path.exists():
        bundle = ev.setup(cfg, device, arithmetic, plan)
        if bundle["order"] != order:
            raise ValueError("The joint baseline used different data, weights or random fields")
        update = fit.load_update(proto.root(cfg), bundle["spec"], "joint", device)
        saved = measure(bundle, update, device)
        sha = resources.save_tensor(cache_path, saved)
        atomic_json(meta_path, dict(order=order, code=code, sha256=sha))
    meta = resources.read_json(meta_path)
    if meta["order"] != order or meta["code"] != code or file_hash(cache_path) != meta["sha256"]:
        raise ValueError("Wrong or outdated symmetry cache")
    cache = torch.load(cache_path, weights_only=True, map_location="cpu")
    rows, members, diffs, predictions = audit_rows(cache, earlier, order)
    tables = {}
    for suffix, data in (("", rows), ("_members", members), ("_paired", diffs)):
        path = proto.RESULTS/(stem+suffix+".csv")
        proto.save_csv(path, data)
        tables[path.name] = file_hash(path)
    advance = passed(rows) if plan == "dev" else None
    atomic_json(proto.RESULTS/(stem+".json"), dict(scope="matched_D4_equivariance", parent=base["tables"],
                groups=VIEWS, code=code, cache=meta["sha256"], tables=tables, passed=advance, predictions=predictions,
                draws=audit.SAMPLES, seed=audit.BOOTSTRAP_SEED))
    for row in rows:
        print(plan, row["source"], row["method"], "correct", row["correct"], "strict", row["strict"],
              "better", row["improved"], "rmse", round(row["rmse"], 4))
    if plan == "dev":
        print("development gate", advance)
    if not recount:
        print("peak MiB", round(torch.cuda.max_memory_allocated()/2**20))
    return advance
