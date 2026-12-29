"""Paired, source-aware counts for the small spatial pilot, without GPU or floating image files."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json, file_hash
from .. import cross_read as cr
from ..resources import read_json
from . import evaluation as ev, protocol as proto


def masks(current, original, normal, source, labels):
    if source == "clean":
        source = cr.RESNET
    ok = {k: current[k] == labels for k in cr.READERS}
    source_ok = ok[source]
    before = original[source] == labels
    eligible = (normal[source] == labels) & ~before
    per_metric = {m: current[m] < original[m] if m == "rmse" else current[m] > original[m] for m in ev.QUALITY}
    better = torch.stack(list(per_metric.values())).all(0)
    all_readers = torch.stack(list(ok.values())).all(0)
    other = torch.stack([v for k, v in ok.items() if k != source]).all(0)
    return dict(**ok, eligible=eligible, recovered=source_ok & eligible, lost=before & ~source_ok,
                gained=~before & source_ok, improved=better, strict=eligible & source_ok & better,
                others_all=other, all_correct=all_readers, all_strict=eligible & all_readers & better,
                **{"improved_"+m: v for m, v in per_metric.items()})


def summarize(group, inputs, name, source, y):
    metrics = group["metrics"][source]
    raw = inputs["metrics"][source]
    normal = inputs["metrics"]["clean"]
    reader = cr.RESNET if source == "clean" else source
    indicators = masks(metrics, raw, normal, source, y)
    clean_branch = group["metrics"]["clean"][reader] == y
    row = dict(method=name, source=source, n=len(y), correct=int(indicators[reader].sum()),
               clean_lost=int(((normal[reader] == y) & ~clean_branch).sum()),
               both=int((clean_branch & indicators[reader]).sum()),
               **{k: int(v.sum()) for k, v in indicators.items()})
    for k in (*ev.QUALITY, "change"):
        row[k] = float(metrics[k].double().mean())
    for metric in ("gain", "bias_gain", "error_gain", "residual_rms"):
        row[metric] = "" if source == "clean" else float(group["paths"][source, 20][metric].double().mean())
    return row, indicators


def trajectory(group, name, source, labels):
    for (route, step), result in group["paths"].items():
        if route != source:
            continue
        row = dict(method=name, source=source, step=step, n=len(labels),
                   correct=int((result["predicted"] == labels).sum()), rmse=float(result["rmse"].double().mean()))
        for k in ("gain", "cosine", "paired_rms", "orthogonal", "bias_gain", "error_gain", "residual_rms"):
            row[k] = "" if k not in result else float(result[k].double().mean())
        if abs(row["rmse"]-float(group["metrics"][source]["rmse"].double().mean())) > 1.e-4 and step == 20:
            raise ValueError("Wrong final image")
        yield row


def comparisons(records, source, labels):
    reader = cr.RESNET if source == "clean" else source
    selected = [(a, b) for a, b in (("paired", "local"), ("paired", "direction"), ("local", "joint"),
                                     ("direction", "joint"), ("paired", "joint"))]
    selected.extend((name, "joint") for name in records if name.startswith("joint_"))
    selected.append(("input", "joint"))
    for first, second in selected:
        if first not in records or second not in records:
            continue
        row = dict(first=first, second=second, source=source, n=len(labels))
        for key in (reader, "strict", "improved", "all_correct"):
            a, b = records[first][0][key], records[second][0][key]
            name = "correct" if key == reader else key
            row[name+"_first_only"] = int((a & ~b).sum())
            row[name+"_second_only"] = int((b & ~a).sum())
        for k in ev.QUALITY:
            a, b = (records[name][1][k].double() for name in (first, second))
            row["delta_"+k] = float((b-a).mean())
            row["better_"+k] = int((b < a if k == "rmse" else b > a).sum())
        yield row


def write(plan, protocol, groups, labels):
    steps, rows, paired, decisions = [], [], [], {}
    if list(groups) != protocol["methods"] or not torch.equal(labels, torch.arange(10).repeat(len(labels)//10)):
        raise ValueError("Invalid methods or labels")
    for source in protocol["sources"]:
        records, data = {}, {}
        for name, group in groups.items():
            row, flags = summarize(group, groups["input"], name, source, labels)
            values = group["metrics"][source]
            records[name] = (flags, values)
            rows.append(row)
            steps.extend(trajectory(group, name, source, labels))
            data[name] = {k: "".join(map(str, values[k].tolist())) for k in cr.READERS}
            data[name].update({k: "".join("1" if v else "0" for v in flags[k]) for k in ("strict", "improved")})
        paired.extend(comparisons(records, source, labels))
        decisions[source] = data
    hashes = {}
    for name, table in ((plan, rows), (plan+"_paths", steps), (plan+"_paired", paired)):
        path = proto.RESULTS/(name+".csv")
        proto.save_csv(path, table)
        hashes[name] = file_hash(path)
    atomic_json(proto.RESULTS/(plan+".json"), dict(protocol=protocol, predictions=decisions, tables=hashes,
                                                  summarizer=file_hash(__file__)))
    return rows


def verify(plan):
    report = read_json(proto.RESULTS/(plan+".json"))
    for key, digest in report["tables"].items():
        if file_hash(proto.RESULTS/(key+".csv")) != digest:
            raise ValueError("Summary mismatch")
    return report
