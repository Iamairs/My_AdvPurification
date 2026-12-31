"""汇总追加核对，和第一轮同 ID/同场配对。附独立读图、方向与掩码诊断。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import io
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.research.diffpure.reference_mechanism.image_measures import bright
from advpur.research.local_reliability import protocol as p, refinement as f
from scripts.research.local_reliability import report as rep, follow

CORE = ("raw", "dc200", "top15", "u200", "direct120", "direct20", "local", "single", "projected",
        "direction_shift", "local_only", "rms", "shifted", "global", "local_single", "brightness",
        "terminal", "probe", "double_probe", "simple", "input", "flat", "linear", "clean_only",
        "clean_plain", "sibling", "sibling_plain", "positive", "half", "uniform_half", "probe_one")


def avg(u):
    return float(u.double().mean())


def measure_regions(name, rec, clean, x, y):
    """逐片等权。干净和攻击单独计算掩码，统计实际区域。"""
    m = rec["mask"].flatten(1).bool()
    c = clean["mask"].flatten(1).bool()
    error = rep.flat(rec["output"]-x)*255
    delta = rep.flat(y-x)
    mass = delta.square().sum(1)
    bright_mask = bright(x)
    diff = rep.flat(rec["output"]-clean["output"])*255
    gain = (rep.flat(rec["output"]-x).square()-rep.flat(y-x).square())
    norm = diff.square().sum(1)
    valid = mass > 1.e-12
    moved = m ^ c
    return dict(method=name, area=avg(m), iou=avg((m & c).sum(1)/(m | c).sum(1).clamp_min(1)),
                n_nonzero=int(valid.sum()),
                energy=avg(((m*delta.square()).sum(1)/mass)[valid]),
                bright_share=avg((m & bright_mask).sum(1)/bright_mask.sum(1)),
                bright_rmse=avg(((bright_mask*error.square()).sum(1)/bright_mask.sum(1)).sqrt()),
                other_rmse=avg((((~bright_mask)*error.square()).sum(1)/(~bright_mask).sum(1)).sqrt()),
                inside_excess_mse=avg((m*gain).sum(1)/m.sum(1))*255**2,
                moved=avg(moved[valid]), switch_energy=avg(((moved*diff.square()).sum(1)/norm)[norm>1.e-12]))


def axis(u, v):
    return F.cosine_similarity(rep.flat(u), rep.flat(v))


def motion(label, u, left, right):
    """先比较每张图，再求平均。left 输入变化，right 为实际低档修正。"""
    valid = rep.flat(left).square().sum(1) > 1.e-12
    return dict(component=label, n=int(valid.sum()),
                rms=avg(rep.flat(u)[valid].square().mean(1).sqrt())*255.,
                cos_to_attack=avg(axis(u, left)[valid]), cos_to_probe=avg(axis(u, right)[valid]),
                projection=avg(rep.projection(u, left)[valid]),
                delta_projection=avg(rep.projection(left, u)[valid].nan_to_num()))


def analyze(tab, selected):
    methods = list(dict.fromkeys([*CORE, *selected]))
    raw = {k: tab.load("raw", k) for k in tab.groups}
    clean_image = raw["clean"]["output"]
    protocol = follow.secondary(tab)[1]
    if not set(selected) <= set(f.DIRECTIONS+f.FUSIONS+f.MASKS):
        raise ValueError("未登记的后续对照")
    names = [path.split("/")[1] for path in tab.meta["ids"][:10]]
    pair, summary, regions, cases, effects, confusions = {}, [], [], [], [], []
    def record(m, k):
        return follow.read(tab, m, k) if m in selected else tab.load(m, k)

    for method in methods:
        original = record(method, "clean")
        parts = []
        for key in tab.groups:
            data = original if key == "clean" else record(method, key)
            scores, preds = rep.scores(tab, data, raw[key], raw["clean"], original)
            parts.append(scores)
            if method in selected:
                for j, label in enumerate(tab.labels.tolist()):
                    cases.append(dict(variant=method, group=rep.group_name(key), index=j, label=label,
                        predictions="|".join(map(str, preds[:, j].tolist())),
                        **{k: round(float(scores[k][j]), 7) if np.isfinite(scores[k][j]) else ""
                           for k in rep.QUALITY+("projection", "pair_rmse")}))
            counts = Counter((names[int(label)], names[int(pred)]) for pred, label, good in
                             zip(preds[0], tab.labels, raw[key]["scores"]["resnet18"].eq(tab.labels))
                             if pred != label.item() and (key != "clean" or good))
            for (actual, prediction), number in counts.most_common():
                confusions.append(dict(variant=method, group=rep.group_name(key), actual=actual,
                                       prediction=prediction, count=number))
            if key != "clean" and method in (*f.MASKS, "top15", "dc200"):
                region = measure_regions(method, data, original, clean_image, raw[key]["output"])
                regions.append(dict(group=rep.group_name(key), **region))
        for group, items in [(rep.group_name(k), [d]) for k, d in zip(tab.groups, parts)]+[("attack_mean", parts[1:])]:
            combined = rep.combine(items)
            pair[method, group] = combined
            stats = rep.collapse(method, group, combined, tab.plans.get(method))
            summary.append(stats)
            if group == "attack_mean":
                print(method, stats["correct"], *(round(stats[k], 4) for k in rep.METRICS),
                      "improving", stats["recovered_rmse"], stats["recovered_all"])
    for key in tab.groups[1:]:
        y = raw[key]["output"]
        low = tab.load("probe_one", key)["output"]-y
        def diff(a, b):
            return record(a, key)["output"]-record(b, key)["output"]
        for label, a, b in [("low_even", "probe_one", "raw"), ("low_projected", "probe", "raw"),
                            ("direct_path", "direct20", "raw"), ("local_guide", "local", "local_only"),
                            ("shifted_guide", "direction_shift", "local_only"), ("guide", "single", "direct20"),
                            ("positive_guide", "positive", "direct20"), ("odd_effect", "positive", "single"),
                            ("positive_path", "positive", "raw"), ("single_path", "single", "raw"),
                            ("odd_probe", "positive_alone", "single_alone"),
                            ("synthetic_odd_effect", "matched_z", "single")]:
            if a not in methods or b not in methods:
                continue
            effects.append(dict(group=rep.group_name(key), **motion(label, diff(a, b), y-clean_image, low)))
    return pair, summary, regions, cases, effects, confusions, protocol


def intervals(tab, pair, selected):
    comparisons = [(a, b) for a in ("positive", "single", "projected", "terminal", "positive_confidence",
                   "positive_anchor", "confidence", "coherence")
                   for b in ("raw", "direct20", "u200", "dc200", "direct120", "probe_one",
                             "terminal", "double_probe", "single", "projected", "local", "positive") if a != b]
    comparisons += [("positive", k) for k in f.DIRECTIONS+("positive_alone", "end_plus", "end_plus_equal", "double_plus")]
    comparisons += [("positive_confidence", k) for k in ("positive_global", "positive_shift", "positive_anchor")]
    comparisons += [("confidence", k) for k in ("image_confidence", "shift_confidence", "double_anchor")]
    comparisons += [("local", k) for k in ("shifted", "global", "rms", "brightness", "direction_shift",
                                            "local_single", "linear", "flat")]
    comparisons += [("response15", k) for k in ("shift_response15", "stable15", "top15", "dc200", "u200")]
    comparisons += [("half_mix", "single"), ("double_anchor", "double_probe"), ("half_mix", "double_probe")]
    weights = rep.bootstrap(tab.labels.numpy())
    stats = []
    for a, b in comparisons:
        if (a, "clean") not in pair or (b, "clean") not in pair:
            continue
        for group in [rep.group_name(k) for k in tab.groups]+["attack_mean"]:
            delta = rep.paired(pair[a, group], pair[b, group], weights)
            stats.append(dict(left=a, right=b, group=group, n_ids=len(tab.labels), **delta))
    return stats


def archive(tab):
    key = tab.split
    dst = p.DOC/"results"/("additional_"+key)
    dst.mkdir(exist_ok=True, parents=True)
    names = [v for methods in follow.settings()["plans"].values() for v in methods]
    pair, summary, regions, cases, effects, confusions, protocol = analyze(tab, names)
    earlier = { (r["variant"], r["group"]): r for r in csv.DictReader(
        (tab.dst/"summary.csv").read_text(encoding="utf-8").splitlines()) }
    for row in summary:
        if row["variant"] in names:
            continue
        source = earlier[row["variant"], row["group"]]
        for metric in rep.METRICS+("correct", "broken", "fixed", "recovered", "recovered_all"):
            if abs(float(row[metric])-float(source[metric])) > 1.e-7:
                raise AssertionError((row, source))
    stats = intervals(tab, pair, names)
    for file, rows in [("summary", summary), ("paired", stats), ("regions", regions), ("effects", effects),
                       ("confusions", confusions)]:
        rep.save(dst/(file+".csv"), rows)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(cases[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases)
    (dst/"per_image.csv.gz").write_bytes(gzip.compress(text.getvalue().encode("utf-8"), mtime=0))
    replay = list(csv.DictReader((follow.secondary(tab)[0]/"actual_positive/summary.csv").read_text(
        encoding="utf-8").splitlines()))
    if [r["group"] for r in replay] != tab.groups:
        raise ValueError("缺少直接正号复核")
    atomic_json(dst/"protocol.json", dict(exploratory=True, identity=protocol, protocol_sha256=json_hash(protocol),
                earlier_protocol=f"../{key}/protocol.json", code=p.dc.code_hashes(__file__, rep.__file__),
                actual_replay={r["group"]: {k: float(r[k]) for k in ("max_abs", "prediction_diff")} for r in replay},
                seed=tab.seed, groups=tab.groups, ids=json_hash(tab.meta["ids"]), readers=list(rep.READERS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    archive(rep.Table(args.split))
