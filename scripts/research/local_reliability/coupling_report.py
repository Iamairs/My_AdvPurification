"""按原片比较相同推理条件下的训练因素，分解随机场和原扰动方向的误差。"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.research.local_reliability import coupling as c, protocol as p, refinement as f
from scripts.research.local_reliability import follow, report as rep, transfer


REFERENCE = ("raw", "dc200", "top15", "response15", "u200", "clean_plain", "sibling_plain",
             "direct120", "direct20", "probe_one", "double_probe", "positive_alone", "double_plus",
             "projected", "positive", "actual_positive", "matched_random", "matched_z", "end_plus",
             "single", "odd", "reverse_odd")
NEW = (*c.WEIGHTS, *c.CONTROLS)


def fetch(tab, name, key):
    if name in NEW:
        return transfer.read(tab, name, key)
    if name in f.FUSIONS+f.DIRECTIONS+f.MASKS:
        return follow.read(tab, name, key)
    return tab.load(name, key)


def mse_axes(out, normal, x, y):
    """相对原片的真实像素误差。投影轴仅在输入确实改变时有定义。"""
    error = rep.flat(out)*255-rep.flat(x)*255
    clean_error = rep.flat(normal)*255-rep.flat(x)*255
    delta = rep.flat(y)*255-rep.flat(x)*255
    response = error-clean_error
    denom = delta.square().sum(1)
    valid = denom > 1.e-12
    proj = (error*delta).sum(1)[valid]/denom[valid]
    axial = proj[:, None]*delta[valid]

    def energy(u):
        return u.square().mean(1)

    parts = dict(total=energy(error), clean_cost=energy(clean_error), response_cost=energy(response),
                 interaction=2*(clean_error*response).mean(1), input_mse=energy(delta))
    for k, a in (("axis", energy(axial)), ("off_axis", energy(error[valid]-axial)), ("coefficient", proj)):
        vals = torch.full_like(denom, float("nan"))
        vals[valid] = a
        parts[k] = vals
    torch.testing.assert_close(parts["total"], parts["clean_cost"]+parts["response_cost"]+parts["interaction"])
    torch.testing.assert_close(parts["total"][valid], (parts["axis"]+parts["off_axis"])[valid])
    return {k: v.numpy() for k, v in parts.items()}


def symmetry(plus, minus, average, x):
    """均值图的浮点舍入误差单独核对。返回逐图平方误差，先算 MSE 再做汇总。"""
    torch.testing.assert_close(average, (plus+minus)*.5, rtol=0, atol=0)
    a, b = (rep.flat(v)*255-rep.flat(x)*255 for v in (plus, minus))
    mse = (a.square()+b.square()).mean(1)*.5
    even, odd = [(.5*component).square().mean(1) for component in (a+b, a-b)]
    torch.testing.assert_close(even+odd, mse, rtol=1.e-12, atol=1.e-10)
    torch.testing.assert_close((rep.flat(average)*255-rep.flat(x)*255).square().mean(1), even,
                               rtol=2.e-6, atol=1.e-5)
    return dict(both_mse=mse.numpy(), even_mse=even.numpy(), odd_mse=odd.numpy())


def record_row(name, group, arrays):
    ok = np.isfinite(arrays["axis"])
    reduced = {k: float(v.mean()) for k, v in arrays.items() if k not in ("axis", "off_axis", "coefficient")}
    for k in ("total", "axis", "off_axis", "coefficient"):
        reduced[k+"_valid"] = float(arrays[k][ok].mean()) if ok.any() else ""
    return dict(variant=name, group=group, n=ok.size, n_nonzero=int(ok.sum()), **reduced)


def analyze(tab):
    keys = tab.groups
    pairs, summary, cases, decomposition, sym = {}, [], [], [], []
    raw = {k: tab.load("raw", k) for k in keys}
    x = raw["clean"]["output"]
    table = rep.bootstrap(tab.labels.numpy())
    for method in (*REFERENCE, *NEW):
        normal = fetch(tab, method, "clean")
        items, components = [], []
        for key in keys:
            rec = normal if key == "clean" else fetch(tab, method, key)
            scores, pred = rep.scores(tab, rec, raw[key], raw["clean"], normal)
            items.append(scores)
            components.append(mse_axes(rec["output"], normal["output"], x, raw[key]["output"]))
            np.testing.assert_allclose(scores["rmse"]**2, components[-1]["total"], atol=1.e-4, rtol=1.e-6)
            if method in NEW:
                for i, label in enumerate(tab.labels.tolist()):
                    cases.append(dict(variant=method, group=rep.group_name(key), index=i, label=label,
                        predictions="|".join(map(str, pred[:, i].tolist())),
                        **{k: round(float(scores[k][i]), 7) if np.isfinite(scores[k][i]) else ""
                           for k in rep.QUALITY+("projection", "pair_rmse")}))
            if method == "symmetric":
                sym.append(symmetry(fetch(tab, "actual_positive", key)["output"],
                                    fetch(tab, "mirror", key)["output"], rec["output"], x))
        for group, idx in [(rep.group_name(k), [i]) for i, k in enumerate(keys)]+[
                ("attack_mean", list(range(1, len(keys))))]:
            stack = rep.combine([items[i] for i in idx])
            pairs[method, group] = stack
            summary.append(rep.collapse(method, group, stack, tab.plans.get(method)))
            part = rep.combine([components[i] for i in idx])
            decomposition.append(record_row(method, group, part))
            if group == "attack_mean":
                print(method, summary[-1]["correct"], *(round(summary[-1][m], 4) for m in rep.METRICS))
    symmetry_rows = []
    for group, series in [(rep.group_name(k), [v]) for k, v in zip(keys, sym)]+[("attack_mean", sym[1:])]:
        values = {k: float(v.mean()) for k, v in rep.combine(series).items()}
        symmetry_rows.append(dict(group=group, **values, odd_share=values["odd_mse"]/values["both_mse"]))
    comparisons = [("actual_positive", name) for name in (*NEW, "positive", "direct20", "single", "matched_z",
                    "end_plus", "direct120", "double_plus")]
    comparisons += [("shared_positive", "clean_plain"), ("wide_positive", "sibling_plain"),
                    ("paired_to_clean", "shared_positive"), ("clean_to_paired", "shared_positive"),
                    ("clean_to_paired", "direct20"), ("paired_to_clean", "clean_plain"),
                    ("shift_odd", "single"), ("gaussian_only", "direct20")]
    comparisons += [("symmetric", k) for k in ("raw", "direct20", "direct120", "double_plus", "double_probe",
                                               "actual_positive", "single", "mirror")]
    contrasts = []
    for left, right in comparisons:
        for group in [rep.group_name(k) for k in keys]+["attack_mean"]:
            diff = rep.paired(pairs[left, group], pairs[right, group], table)
            contrasts.append(dict(left=left, right=right, group=group, n_ids=len(tab.labels), **diff))
    return summary, cases, decomposition, symmetry_rows, contrasts


def archive(tab):
    folder = p.DOC/"results"/("coupling_"+tab.split)
    folder.mkdir(exist_ok=True, parents=True)
    summary, cases, decomp, sym, pairs = analyze(tab)
    earlier = {}
    for prefix in ("", "additional_"):
        stream = folder.parent/(prefix+tab.split)/"summary.csv"
        earlier.update({(r["variant"], r["group"]): r for r in csv.DictReader(
            stream.read_text(encoding="utf-8").splitlines())})
    for row in summary:
        if row["variant"] in REFERENCE:
            ref = earlier[row["variant"], row["group"]]
            for key in (*rep.METRICS, "correct", "recovered", "recovered_rmse", "recovered_all"):
                if abs(float(ref[key])-float(row[key])) > 1.e-7:
                    raise AssertionError((key, row, ref))
    for name, records in [("summary", summary), ("decomposition", decomp), ("symmetry", sym), ("paired", pairs)]:
        rep.save(folder/(name+".csv"), records)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(cases[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases)
    (folder/"per_image.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), mtime=0))
    meta = transfer.binding(tab)[1]
    atomic_json(folder/"protocol.json", dict(exploratory=True, identity=meta, protocol_sha256=json_hash(meta),
                earlier=f"../{tab.split}/protocol.json", seed=tab.seed, ids=json_hash(tab.meta["ids"]),
                groups=tab.groups, readers=list(rep.READERS), code=p.dc.code_hashes(__file__, rep.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    archive(rep.Table(args.split))
