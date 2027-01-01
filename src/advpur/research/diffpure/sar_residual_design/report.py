"""Analyze one complete, paired fixed-attack comparison. The statistical unit is a chip."""

from collections import defaultdict

import numpy as np
import torch

from ....common.artifacts import atomic_json, file_hash
from . import cohort, compare, protocol as p
from .statistics import intervals

DOC = cohort.DOC
METRICS = compare.METRICS
GATES = ("amplitude", "layout", "abs_gap", "a_left", "a_right", "u_left", "u_right")


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def percentage(num, den):
    return 100 * float(num) / int(den) if den else ""


def joint(clean, raw, hit, quality, input_quality):
    """Improvement relative to the *attacked input*, always on the same image."""
    eligible = clean & ~raw
    restored = eligible & hit
    rmse = quality[..., 0] < input_quality[..., 0]
    all_four = rmse & (quality[..., 1:] > input_quality[..., 1:]).all(-1)
    return dict(eligible=eligible, recovered=restored, joint_rmse=restored & rmse,
                joint_four=restored & all_four)


def score_row(hit, quality, change, flags):
    counts = {k: int(v.sum()) for k, v in flags.items()}
    return dict(n=hit.size, correct=int(hit.sum()), accuracy=100 * mean(hit),
                **{m: mean(quality[..., j]) for j, m in enumerate(METRICS)},
                change_from_input=mean(change), **counts,
                recovery_pct=percentage(counts["recovered"], counts["eligible"]),
                joint_rmse_pct=percentage(counts["joint_rmse"], counts["eligible"]),
                joint_four_pct=percentage(counts["joint_four"], counts["eligible"]))


def pass_rule(low, rmse, ssim, reference, targets):
    return (low > targets["accuracy_difference_pp"] and rmse <= reference["rmse"] *
            (1 - targets["rmse_reduction"]) and ssim > reference["ssim"] + targets["ssim_difference"])


def read_all(root, native):
    lock = p.read(DOC / "lock.json")
    meta = p.read(DOC / "cohort.json")
    data = {}
    checksums = {}
    for i, route in enumerate(meta["routes"]):
        parts = ["main", "native"] if native else ["main"]
        data[route] = {k: {} for k in ("images", "direct", "gates")}
        for family in parts:
            result = compare.load_results(root, family, i, lock)
            checksums[f"{family}/{route}"] = file_hash(compare.result_path(root, family, i))
            for section, group in result.items():
                if set(group) & set(data[route][section]):
                    raise ValueError("Duplicate route/method")
                data[route][section].update(group)
        expected = data["clean"]
        for key in expected:
            if list(data[route][key]) != list(expected[key]):
                raise ValueError("Incomplete comparison")
        for sample in data[route]["images"].values():
            if (sample["pred"].shape != (len(meta["ids"]), 4)
                    or sample["quality"].shape != (len(meta["ids"]), 4)
                    or not sample["quality"].isfinite().all()):
                raise ValueError("Unexpected per-chip record")
    return meta, data, checksums


def clean_table(data, labels):
    rows = []
    clean = data["clean"]
    raw = clean["images"]["input"]["pred"].numpy() == labels[:, None]
    for kind in ("images", "direct"):
        for name, sample in clean[kind].items():
            hits = (sample["pred"] if kind == "images" else sample).numpy() == labels[:, None]
            for i, reader in enumerate(cohort.READERS[:hits.shape[1]]):
                h, base = hits[:, i], raw[:, i]
                lost, rescued = int((base & ~h).sum()), int((~base & h).sum())
                rows.append(dict(method=name, reader=reader, n=len(labels), correct=int(h.sum()),
                                 accuracy=100 * mean(h), original_correct=int(base.sum()),
                                 lost=lost, loss_pct=percentage(lost, base.sum()),
                                 original_wrong=int((~base).sum()), rescued=rescued,
                                 rescue_pct=percentage(rescued, (~base).sum()),
                                 **{m: mean(sample["quality"][:, j].numpy()) if kind == "images" else ""
                                    for j, m in enumerate(METRICS)}))
    return rows


def stack_routes(data, routes, method):
    samples = [data[k]["images"][method] for k in routes]
    return tuple(torch.stack([v[k] for v in samples]).numpy() for k in ("pred", "quality", "change"))


def collect(data, labels, routes):
    indices = [cohort.READERS.index(s.split("/")[0]) for s in routes]
    clean = data["clean"]["images"]["input"]["pred"].numpy() == labels[:, None]
    base = clean.T[indices]
    row = np.arange(len(indices))
    result = {}
    raw = data["clean"]["images"]
    for key in ("input", *[k for k in raw if k != "input"]):
        preds, quality, change = stack_routes(data, routes, key)
        hit = preds[row, :, indices] == labels[None, :]
        if key == "input":
            input_hit, input_quality = hit, quality
        flags = joint(base, input_hit, hit, quality, input_quality)
        result[key] = dict(pred=preds, hit=hit, quality=quality, change=change, flags=flags)
    return result


def selected(v, rows, chips):
    part = np.ix_(rows, chips)
    return score_row(v["hit"][part], v["quality"][part], v["change"][part],
                     {name: flag[part] for name, flag in v["flags"].items()})


def grouped_indices(routes):
    yield "all", "all", list(range(len(routes)))
    for src in cohort.READERS:
        yield "source", src, [i for i, r in enumerate(routes) if r.split("/")[0] == src]
    for attack in cohort.ATTACKS:
        yield "attack", attack, [i for i, r in enumerate(routes) if r.split("/")[1].split("_")[0] == attack]
    for i, route in enumerate(routes):
        yield "condition", route, [i]


def differences(outputs, method, reference, rows, chips, labels, meta):
    part = np.ix_(rows, chips)
    a, b = outputs[method], outputs[reference]
    left, right = a["hit"][part], b["hit"][part]
    diff = (left.astype(float) - right) * 100
    dq = a["quality"][part].astype(float) - b["quality"][part]
    values = np.column_stack((diff.mean(0), dq.mean(0)))
    lo, hi = intervals(values, labels[chips], meta["bootstrap_seed"], meta["bootstrap_draws"])
    info = dict(reference=reference, gain=int((left & ~right).sum()), loss=int((right & ~left).sum()))
    for j, name in enumerate(("acc_pp", *METRICS)):
        info.update({f"{name}_difference": mean(values[:, j]), f"{name}_low": lo[j], f"{name}_high": hi[j]})
    return info


def group_tables(meta, outputs, routes, labels, budget, tables):
    all_ids = np.arange(len(labels))
    previous = np.array(meta["previously_used"])
    splits = [(kind, name, idx, all_ids) for kind, name, idx in grouped_indices(routes)]
    for name, mask in (("other_120", ~previous), ("prior_80", previous)):
        splits.append(("prior", name, list(range(len(routes))), all_ids[mask]))
    for i, name in enumerate(meta["classes"]):
        splits.append(("class", name, list(range(len(routes))), all_ids[labels == i]))
    for kind, name, idx, chips in splits:
        key = dict(budget=budget, scope=kind, group=name, originals=len(chips), conditions=len(idx))
        for method, v in outputs.items():
            score = selected(v, idx, chips)
            tables["breakdown"].append(dict(**key, method=method, **score))
        refs = ["S"] if kind != "all" else [k for k in outputs if k != "Q"]
        for reference in refs:
            d = differences(outputs, "Q", reference, idx, chips, labels, meta)
            tables["paired_Q"].append(dict(**key, **d))
        if kind == "all":
            base = selected(outputs["S"], idx, chips)
            for method, v in outputs.items():
                summary = selected(v, idx, chips)
                comparison = differences(outputs, method, "S", idx, chips, labels, meta)
                condition = v["hit"].mean(1)
                worst = int(condition.argmin())
                tables["summary"].append(dict(budget=budget, method=method, originals=len(chips), **summary,
                    macro_accuracy=100 * mean([mean(v["hit"][:, labels == k]) for k in range(10)]),
                    weakest=routes[worst], weakest_accuracy=100 * condition[worst],
                    delta_pp=comparison["acc_pp_difference"], low=comparison["acc_pp_low"],
                    high=comparison["acc_pp_high"], gain=comparison["gain"], loss=comparison["loss"],
                    rmse_reduction_pct=100 * (1 - summary["rmse"] / base["rmse"]),
                    passed=int(pass_rule(comparison["acc_pp_low"], summary["rmse"], summary["ssim"],
                                         base, meta["thresholds"]))))


def direct_and_cross(meta, data, outputs, routes, labels, budget, tables):
    # Single output, evaluated by all four readers without regeneration.
    for kind, name, rows in grouped_indices(routes):
        for key, sample in outputs.items():
            matched = sample["pred"][rows] == labels[None, :, None]
            tables["cross"].append(dict(budget=budget, scope=kind, group=name, method=key,
                                        n=len(rows) * len(labels), source_accuracy=100 * mean(sample["hit"][rows]),
                                        **{reader: 100 * mean(matched[:, :, j]) for j, reader in enumerate(cohort.READERS)}))
        for key in ("mlp120", "linear120", "historic_resnet"):
            label = cohort.READERS[0] if key == "historic_resnet" else None
            keep = [i for i in rows if label is None or routes[i].split("/")[0] == label]
            if not keep:
                continue
            hits = []
            for i in keep:
                j = cohort.READERS.index(routes[i].split("/")[0])
                hits.append(data[routes[i]]["direct"][key][:, j].numpy() == labels)
            hit = np.stack(hits)
            q = outputs["Q"]["hit"][keep]
            delta = ((q.astype(float) - hit) * 100).mean(0)
            lo, hi = intervals(delta[:, None], labels, meta["bootstrap_seed"], meta["bootstrap_draws"])[:, 0]
            tables["direct"].append(dict(budget=budget, scope=kind, group=name, method=key,
                                         sources="resnet18" if label else "matched", n=hit.size,
                                         correct=int(hit.sum()), accuracy=100 * mean(hit),
                                         Q_correct=int(q.sum()), Q_minus_direct=mean(delta), low=lo, high=hi))


def specificity(meta, outputs, routes, labels, budget, tables):
    """Compare change on the attacked reader with the other three on identical outputs."""
    columns = np.array([cohort.READERS.index(r.split("/")[0]) for r in routes])
    diag = np.arange(len(cohort.READERS))[None, :] == columns[:, None]
    src = np.arange(len(routes))
    raw = outputs["input"]["pred"][src, :, columns]
    s = outputs["S"]
    ref = s["pred"] == labels[None, :, None]
    for method, values in outputs.items():
        hits = values["pred"] == labels[None, :, None]
        other = np.where((~diag)[:, None, :], hits, 0).sum(2) / (len(cohort.READERS) - 1)
        delta = hits.astype(float) - ref
        diag_diff = delta[src, :, columns]
        off_diff = np.where((~diag)[:, None, :], delta, 0).sum(2) / (len(cohort.READERS) - 1)
        failures = s["hit"] & ~values["hit"]
        failures_on_error = failures & (raw != labels[None, :])
        wrong = values["pred"][src, :, columns]
        for kind, name, rows in grouped_indices(routes):
            if kind != "all" and method != "Q":
                continue
            stats = np.column_stack([x[rows].mean(0) * 100 for x in (
                diag_diff, off_diff, diag_diff - off_diff)])
            lo, hi = intervals(stats, labels, meta["bootstrap_seed"], meta["bootstrap_draws"])
            item = dict(budget=budget, method=method, scope=kind, group=name, originals=len(labels),
                        n=len(rows) * len(labels), source=100 * mean(values["hit"][rows]),
                        other_three=100 * mean(other[rows]), lost_vs_S=int(failures[rows].sum()),
                        lost_all_other_correct=int((failures & (other == 1))[rows].sum()),
                        lost_with_input_wrong=int(failures_on_error[rows].sum()),
                        back_to_input_error=int((failures_on_error & (raw == wrong))[rows].sum()))
            for j, field in enumerate(("source_change", "other_change", "difference")):
                item.update({field: mean(stats[:, j]), field + "_low": lo[j], field + "_high": hi[j]})
            tables["specificity"].append(item)


def compare_readers(meta, outputs, routes, labels, budget, tables):
    """Control for the reader: compare attacks on this reader with attacks on the other three."""
    for j, reader in enumerate(cohort.READERS):
        own = np.array([r.split("/")[0] == reader for r in routes])
        correct = {k: (v["pred"][:, :, j] == labels[None, :]).astype(float) for k, v in outputs.items()}
        diff = (correct["Q"] - correct["S"]) * 100
        x, y = diff[own].mean(0), diff[~own].mean(0)
        values = np.column_stack([x, y, x - y])
        lo, hi = intervals(values, labels, meta["bootstrap_seed"], meta["bootstrap_draws"])
        item = dict(budget=budget, reader=reader, originals=len(labels), targeted_n=int(own.sum() * len(labels)),
                    other_n=int((~own).sum() * len(labels)))
        for k in ("S", "Q"):
            item[k + "_targeted"] = mean(correct[k][own]) * 100
            item[k + "_other"] = mean(correct[k][~own]) * 100
        for col, name in enumerate(("targeted_delta", "other_delta", "gap")):
            item.update({name: mean(values[:, col]), name + "_low": lo[col], name + "_high": hi[col]})
        tables["same_reader"].append(item)


def clean_differences(data, labels, meta):
    clean = data["clean"]["images"]
    masks = {k: clean[k]["pred"].numpy() == labels[:, None] for k in ("input", "Q", "S")}
    rng = np.random.default_rng(meta["bootstrap_seed"])
    weights = np.zeros((meta["bootstrap_draws"], len(labels)), dtype=np.int32)
    for cls in np.unique(labels):
        take = np.flatnonzero(labels == cls)
        weights[:, take] = rng.multinomial(len(take), np.full(len(take), 1 / len(take)), len(weights))
    rows = []
    for label, keep, positive in (("correct", np.ones_like(masks["Q"]), True),
                                  ("lost", masks["input"], False), ("rescued", ~masks["input"], True)):
        denominator = keep.sum(1)
        q, s = [(keep & (masks[k] == positive)).sum(1) for k in ("Q", "S")]
        den = weights @ denominator
        delta = ((weights @ (q - s))[den > 0] / den[den > 0]) * 100
        lo, hi = np.quantile(delta, [.025, .975])
        rows.append(dict(scope=label, originals=len(labels), n=int(denominator.sum()), Q=int(q.sum()),
                         S=int(s.sum()), diff_pp=percentage(q.sum() - s.sum(), denominator.sum()),
                         low=lo, high=hi, valid_draws=len(delta)))
    return rows


def chip_tables(meta, data, outputs, routes, labels, budget, tables):
    q, s = outputs["Q"], outputs["S"]
    gates = torch.stack([data[k]["gates"]["Q"] for k in routes]).numpy()
    for i, route in enumerate(routes):
        groups = {"all": np.ones(len(labels), dtype=bool), "lost_vs_S": s["hit"][i] & ~q["hit"][i],
                  "gain_vs_S": ~s["hit"][i] & q["hit"][i], "both_right": s["hit"][i] & q["hit"][i]}
        for key, ids in groups.items():
            if not ids.any():
                continue
            tables["gates"].append(dict(budget=budget, route=route, group=key, n=int(ids.sum()),
                **{k: mean(gates[i, ids, j]) for j, k in enumerate(GATES)}))
    for j, sid in enumerate(meta["ids"]):
        key = dict(budget=budget, id=sid, label=labels[j], previously_used=int(meta["previously_used"][j]))
        tables["chips"].append(dict(**key, **{k: int(v["hit"][:, j].sum()) for k, v in outputs.items()},
                                    **{f"Q_{k}": int(f[:, j].sum()) for k, f in q["flags"].items()},
                                    **{f"Q_{k}_mask": "".join(str(int(z)) for z in f[:, j])
                                       for k, f in q["flags"].items()},
                                    **{f"{name}_{metric}": mean(outputs[name]["quality"][:, j, col])
                                       for name in ("Q", "S", "input") for col, metric in enumerate(METRICS)}))


def summarize(root, *, native=True, dest=DOC):
    meta, data, checksums = read_all(root, native)
    tables = defaultdict(list)
    labels = np.array(meta["labels"])
    tables["clean"] = clean_table(data, labels)
    tables["clean_paired"] = clean_differences(data, labels, meta)
    for budget in (8, 4):
        routes = [s for s in meta["routes"] if s.endswith(f"_{budget}_255")]
        if len(routes) != 12:
            raise ValueError("Missing fixed-attack condition")
        outputs = collect(data, labels, routes)
        group_tables(meta, outputs, routes, labels, budget, tables)
        direct_and_cross(meta, data, outputs, routes, labels, budget, tables)
        specificity(meta, outputs, routes, labels, budget, tables)
        compare_readers(meta, outputs, routes, labels, budget, tables)
        chip_tables(meta, data, outputs, routes, labels, budget, tables)
    for name, rows in tables.items():
        p.save_csv(dest / f"{name}.csv", rows)
    atomic_json(dest / "results.json", dict(includes_native=native, checksums=checksums,
                rows={k: len(v) for k, v in tables.items()}))
    for row in tables["summary"]:
        if row["method"] in ("input", "B", "S", "Q", "texture", "texture30", "upper30", "native", "shrink"):
            print(row["budget"], row["method"], row["correct"], round(row["rmse"], 2), round(row["ssim"], 3),
                  "CI lower", round(row["low"], 2), "joint", row["joint_rmse"], row["joint_four"])
    return tables
