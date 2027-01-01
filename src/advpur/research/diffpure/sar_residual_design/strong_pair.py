"""Post-hoc control: keep the same fusion rule but remove the direct path from B.

Separate from the 22-NFE primary. Both candidates use two full guided trajectories.
"""

import itertools
import time

import numpy as np
import torch

from ....common.artifacts import file_hash, json_hash
from ..paired_displacement import mechanism
from ..reference_mechanism.image_measures import measures
from . import cache, cohort, compare, model, protocol as p, readers, report
from .statistics import intervals

DOC = p.DOC / "strong_pair"
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def modes():
    return [(mode, a, u) for mode in ("dual", "pixel")
            for a, u in itertools.product(GRID, repeat=2) if mode == "dual" or a == u]


def name(setting):
    mode, a, u = setting
    return f"{mode}_{a:g}_{u:g}"


def interior(setting):
    return tuple(setting[1:]) not in ((0, 0), (1, 1))


def pair(purifier, image, z):
    traces = mechanism.paired(purifier, image, z, ())
    plus, minus = traces["wide"], traces["other"]
    variance = mechanism.project((plus + minus) * .5, *mechanism.target(plus, minus))
    local = mechanism.shrink(plus, minus)
    return model.describe(variance, local, (traces["dp"] + traces["dn"]) * .5,
                          (traces["dp"] - traces["dn"]) * .5)


def purify(purifier, image, noise, setting):
    if tuple(setting) not in modes():
        raise ValueError("Expected a registered constant")
    return compare.constant(pair(purifier, image, noise), setting)


def decide(rows):
    by_name = {part: {r["method"]: r for r in rows if r["group"] == part}
               for part in ("screen100", "rest313")}
    winners = {}
    for mode in ("dual", "pixel"):
        grid = [r for r in by_name["screen100"].values() if r["mode"] == mode]
        good = [r for r in grid if r["passed"]]
        pick = (min(good, key=lambda r: (r["rmse"], -r["correct"])) if good
                else min(grid, key=lambda r: (-r["correct"], r["rmse"])))
        winners[mode] = pick["method"]
    common = [name(v) for v in modes() if interior(v) and
              all(part[name(v)]["passed"] for part in by_name.values())]
    # No choosing on rest313. It is used only to decide whether the test comparison is warranted.
    fixed = list(dict.fromkeys([*winners.values(), "dual_0.5_0.5", "pixel_0.5_0.5"]))
    return dict(winners=winners, shared_internal_pass=common, proceed=bool(common), locked=fixed)


def assess(pred, metrics, ref_hit, ref_quality, labels, plan):
    pred = np.asarray(pred, dtype=bool)
    delta = (pred.astype(float) - ref_hit) * 100
    lo, hi = intervals(delta.mean(0)[:, None], labels, plan["bootstrap_seed"])[:, 0]
    rmse, ssim = report.mean(metrics[..., 0]), report.mean(metrics[..., 1])
    ref = dict(rmse=report.mean(ref_quality[..., 0]), ssim=report.mean(ref_quality[..., 1]))
    return dict(n=pred.size, correct=int(pred.sum()), accuracy=100 * report.mean(pred),
                rmse=rmse, ssim=ssim, bright_iou=report.mean(metrics[..., 2]), edge_cos=report.mean(metrics[..., 3]),
                delta_pp=report.mean(delta), low=lo, high=hi,
                reduction=100 * (1 - rmse / ref["rmse"]),
                passed=int(report.pass_rule(lo, rmse, ssim, ref, plan["thresholds"])))


@torch.no_grad()
def development(cfg, plan, root, device):
    val = p.development(cfg)["val"]
    pur = p.diffusion(cfg, device)
    net = readers.readers(cfg, device)["resnet18"]
    field = p.noise(val, plan["fields"]["val"])
    batch = plan["batch_generate"]
    packs = []
    for a, z in zip(val.observed.split(batch), field.split(batch), strict=True):
        packs.append(pair(pur, a.to(device), z.to(device)))
    pairs = model.Candidates(*(torch.cat(v) for v in zip(*packs)))
    data, labels = val.clean.to(device), val.labels.numpy()
    subset = p.spatial.sample(val.labels, plan["subset_seed"]).numpy()
    split = {"screen100": subset, "rest313": np.setdiff1d(np.arange(len(val)), subset)}
    if [val.ids[i] for i in subset] != p.read(p.DOC / "screen/protocol.json")["ids"]:
        raise ValueError("Unexpected screen membership")
    path, stamp = cache.path_and_stamp(root, val, "val", "observed", plan["fields"]["val"], batch)
    cached = p.cp.cached(path, stamp)
    s = cached["strong"].to(device)
    # Cached only on validation and bound to the complete original ordering.

    def evaluate(q):
        hits = p.scores(net, q).argmax(1).cpu().numpy() == labels
        result = []
        for a, x in zip(q.split(64), data.split(64), strict=True):
            values = measures(a, x)
            result.append(torch.stack([values[k] for k in compare.METRICS], 1))
        return hits, torch.cat(result).cpu().numpy()

    hit, ref = evaluate(s)
    rows = []
    for spec in modes():
        now, values = evaluate(compare.constant(pairs, spec))
        for group, ix in split.items():
            rows.append(dict(group=group, method=name(spec), mode=spec[0], amplitude=spec[1], layout=spec[2],
                             **assess(now[None, ix], values[None, ix], hit[None, ix], ref[None, ix], labels[ix], plan)))
    p.save_csv(DOC / "validation.csv", rows)
    decision = decide(rows)
    decision.update(scope="post_hoc_candidate_control", version=p.resources.VERSION, model=p.WEIGHT,
                    val_sha=json_hash(val.ids), field=p.resources.tensor_digest([field]), batch=batch,
                    check_sha=file_hash(__file__), nfe=42, test_budget=8)
    cohort.register(DOC / "decision.json", decision)
    print("strong pair", decision, flush=True)
    return decision


def paired_rows(outputs, meta, routes, plan):
    labels = np.array(meta["labels"])
    result, comparisons = [], []
    for kind, group, indices in report.grouped_indices(routes):
        reference = outputs["S"]
        for key, values in outputs.items():
            stats = assess(values["hit"][indices], values["quality"][indices],
                           reference["hit"][indices], reference["quality"][indices], labels, plan)
            flags = values["flags"]
            result.append(dict(scope=kind, group=group, method=key, **stats,
                               **{name: int(v[indices].sum()) for name, v in flags.items()}))
        if kind == "all":
            for key in outputs:
                if not key.startswith("dual_"):
                    continue
                for other in ("variance", "shrink", "Q", "pixel_0.5_0.5"):
                    comparisons.append(dict(method=key, **report.differences(
                        outputs, key, other, indices, np.arange(len(labels)), labels, meta)))
    return result, comparisons


@torch.no_grad()
def test_registered(cfg, plan, root, device, decision):
    chips, fields, ar, meta = cohort.cohort(cfg, plan)
    lock = p.read(cohort.DOC / "lock.json")
    pur = p.diffusion(cfg, device)
    nets = readers.readers(cfg, device)
    routes = [route for route in meta["routes"] if route.endswith("_8_255")]
    specs = {name(v): v for v in modes() if name(v) in decision["locked"]}
    results = {}
    for idx, route in enumerate(["clean", *routes]):
        started = time.monotonic()
        path = root / "strong_pair" / f"{idx:02d}.pt"
        stamp = dict(control=json_hash(decision), route=route, lock=json_hash(lock))
        base = compare.load_results(root, "main", meta["routes"].index(route), lock)
        results[route] = dict(images={k: base["images"][k] for k in ("input", "Q", "S", "variance", "shrink")},
                              direct={})
        if path.with_suffix(".json").exists():
            extra = p.cp.cached(path, stamp)
        else:
            batch = meta["batch"]
            inputs = compare.verified_input(chips, ar, meta, route, nets, device, batch)
            collected = []
            for offset in range(0, len(chips), batch):
                sl = slice(offset, offset + batch)
                x, a, z = [v[sl].to(device) for v in (chips.clean, inputs, fields)]
                candidates = pair(pur, a, z)
                views = {key: compare.constant(candidates, spec) for key, spec in specs.items()}
                measured = compare.evaluate(nets, dict(**views, variance=candidates.light, shrink=candidates.strong), x, a)
                for check in ("variance", "shrink"):
                    original = base["images"][check]
                    repeat = measured.pop(check)
                    for field in ("quality", "pred"):
                        torch.testing.assert_close(repeat[field].cpu(), original[field][sl], rtol=0, atol=0)
                collected.append(measured)
            extra = compare.merge(collected)
            p.cp.stamped_save(path, extra, stamp)
        results[route]["images"].update(extra)
        print(route, round(time.monotonic() - started, 2), "s", flush=True)
    labels = np.asarray(meta["labels"])
    out = report.collect(results, labels, routes)
    rows, paired = paired_rows(out, meta, routes, plan)
    p.save_csv(DOC / "comparison.csv", rows)
    p.save_csv(DOC / "paired.csv", paired)
    p.save_csv(DOC / "clean.csv", report.clean_table(results, labels))
    p.save_csv(DOC / "chips.csv", [dict(id=sid, label=labels[j],
               **{k: int(v["hit"][:, j].sum()) for k, v in out.items()}) for j, sid in enumerate(chips.ids)])


def run(cfg, plan, root, device):
    decision = development(cfg, plan, root, device)
    if decision["proceed"]:
        test_registered(cfg, plan, root, device, decision)
