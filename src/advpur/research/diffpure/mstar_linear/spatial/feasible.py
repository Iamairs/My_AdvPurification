"""Known-budget projection and a boundary diagnostic for the exploratory validation set."""
from __future__ import annotations

from collections import defaultdict

import torch

from .. import first_local, resources
from . import audit, evaluation as ev, evidence, fit, gate, protocol as proto, reverse as rev, summary
from .....common.artifacts import atomic_json, file_hash


def project(estimate, observed, radius=rev.BUDGET):
    """Nearest valid pixel under the known L-infinity observation bound."""
    if estimate.shape != observed.shape or not 0 < radius <= 1:
        raise ValueError("Mismatched input or invalid radius")
    return (observed+(estimate-observed).clamp(-radius, radius)).clamp(0, 1)


def matched(estimate, clipped, observed):
    """Match only the length of the bounded edit, keeping the unconstrained direction."""
    return evidence.match_change(estimate, clipped, observed).clamp(0, 1)


def boundary(x, width=16):
    if min(x.shape[-2:]) <= 2*width:
        raise ValueError("Degenerate boundary control")
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, :, width:-width, width:-width] = False
    return mask


def hybrid(normal, moved, mask):
    """Measure the importance of a region without using the ground-truth image."""
    return torch.where(mask, normal, moved)


def constrained_path(pur, board, update, x, field, maps):
    state = board.start(x, field)
    for k, t in enumerate(board.grid):
        raw, _ = rev.predict(update, board, k, x, state, rev.noise(pur, state, t), maps)
        state, y = rev.advance(board, k, state, project(raw, x))
    return y


def estimates(bundle, update, x, field, refs, board, *, controls=True):
    pur, calibration, gain = bundle["pur"], bundle["calibration"], bundle["gain"]
    maps = rev.context(pur, x, refs, gain, calibration)
    full = rev.trajectory(pur, update, board, x, field, maps)
    output = dict(input=x, joint=full, box=project(full, x))
    output["equal_norm"] = matched(full, output["box"], x)
    output["box_path"] = constrained_path(pur, board, update, x, field, maps)
    if controls:
        shifted = ev.render(pur, board, update, "joint_shift", x, field, refs, calibration, gain)[20]
        mask = boundary(x)
        half = mask.roll((x.shape[-2]//2, x.shape[-1]//2), (-2, -1))
        output.update(half=(x+full)*.5, shift=shifted, shift_box=project(shifted, x),
                      restore_frame=hybrid(full, shifted, mask), restore_equal_area=hybrid(full, shifted, half),
                      restore_interior=hybrid(full, shifted, ~mask))
    return output


def check(original, now):
    for key in ev.cr.READERS:
        if not torch.equal(original[key], now[key]):
            raise ValueError("Joint or input classification mismatch")
    for k in ev.QUALITY:
        torch.testing.assert_close(original[k], now[k], rtol=0, atol=2.e-6)


def summarize(rows, results, y, source, trials):
    for name, record in results.items():
        row, masks = summary.summarize(record, results["input"], name, source, y)
        metrics = record["metrics"][source]
        row["outside"] = float(metrics["outside"].double().mean())
        row["worse_gray_than_joint"] = int((metrics["rmse"] > results["joint"]["metrics"][source]["rmse"]+1.e-5).sum())
        row["max_edit"] = float(metrics["max_edit"].max())
        rows.append(row)
        trials[name] = dict(**{k: "".join(map(str, metrics[k].tolist())) for k in ev.cr.READERS},
                             **{k: "".join(map(str, masks[k].int().tolist())) for k in ("strict", "improved")})


@torch.no_grad()
def run(cfg, device, arithmetic, plan):
    bundle = ev.setup(cfg, device, arithmetic, plan)
    clean = bundle["chips"].clean
    y = bundle["chips"].labels
    folder = proto.root(cfg)
    update = fit.load_update(folder, bundle["spec"], "joint", device)
    board = rev.Schedule(bundle["pur"].process, rev.LEVEL)
    _, earlier = audit.read_cache(plan, cfg)
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    paths = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    changes = defaultdict(lambda: defaultdict(list))
    rows, report = [], {}
    for sl in gate.batches(clean):
        target = clean[sl].to(device)
        field = bundle["field"][sl].to(device)
        refs = [z[sl].to(device) for z in bundle["references"]]
        for source, values in bundle["sources"].items():
            x = values[sl].to(device)
            images = estimates(bundle, update, x, field, refs, board, controls=plan=="dev")
            if source == "clean":
                standard = images
            if (x-target).abs().max() > rev.BUDGET+2.e-6:
                raise ValueError("Projection does not apply to this observation")
            if ((images["box"]-target).abs() > (images["joint"]-target).abs()+2.e-6).any():
                raise ValueError("Invalid projection")
            if "shift" in images:
                diff = images["shift"]-images["joint"]
                mask = boundary(x)
                for k, subset in (("frame", mask), ("interior", ~mask)):
                    changes[source][k].append(first_local.rms(diff[subset].view(len(x), -1)).cpu())
            for name, result in images.items():
                extra = result-x
                track = ev.score_images(result, target, bundle["readers"])
                track["change"] = first_local.rms(extra)
                track["outside"] = (extra.abs() > rev.BUDGET+1.e-6).float().flatten(1).mean(1)
                track["max_edit"] = extra.abs().flatten(1).amax(1)*255
                for key, value in track.items():
                    metrics[name][source][key].append(value.cpu())
                if source != "clean":
                    for k, v in ev.direction(standard[name], result, x-target, target).items():
                        paths[name][source, 20][k].append(v.cpu())
    results = {name: dict(metrics={s: ev.combine(r) for s, r in track.items()},
                          paths={k: ev.combine(r) for k, r in paths[name].items()}) for name, track in metrics.items()}
    frames = {s: {k: float(torch.cat(t).double().mean()) for k, t in g.items()} for s, g in changes.items()}
    intervals = []
    draws = audit.indices(len(y))
    for source in bundle["sources"]:
        for name in ("input", "joint"):
            check(earlier[name]["metrics"][source], results[name]["metrics"][source])
        if "shift" in results:
            check(earlier["joint_shift"]["metrics"][source], results["shift"]["metrics"][source])
        trials = report[source] = {}
        summarize(rows, results, y, source, trials)
        scores = {k: audit.independent(results["input"], v, source, y.numpy()) for k, v in results.items()}
        for a, b in (("joint", "box"), ("equal_norm", "box"), ("box", "box_path")):
            for metric in ("correct", "strict", "improved", "clean_lost", *ev.QUALITY):
                diff = scores[b][metric].astype(float)-scores[a][metric].astype(float)
                intervals.append(dict(source=source, first=a, second=b, metric=metric,
                                      **audit.interval(diff, draws)))
    for r in rows:
        print(plan, r["source"], r["method"], r["correct"], "strict", r["strict"], "better", r["improved"],
              "rmse", round(r["rmse"], 4), "edit", round(r["change"], 4), flush=True)
    data = dict(order=bundle["order"], observations=results)
    cache = resources.save_tensor(folder/("feasible_"+plan+".pt"), data)
    tables = {}
    for suffix, values in (("", rows), ("_paired", intervals)):
        path = proto.RESULTS/("feasible_"+plan+suffix+".csv")
        proto.save_csv(path, values)
        tables[path.name] = file_hash(path)
    atomic_json(proto.RESULTS/("feasible_"+plan+".json"), dict(scope="post_hoc_bounded_observation",
                cache=cache, frame_rms=frames, baseline=summary.verify(plan)["tables"], code=file_hash(__file__),
                predictions=report, tables=tables, bound=rev.BUDGET))
