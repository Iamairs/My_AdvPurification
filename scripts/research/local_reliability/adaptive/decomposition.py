"""事后诊断。同一高斯场下，对齐受扰图和干净图经过同一净化器后的误差。
--export 仅从本地留存的末图提取配对标量，--verify 仅需 NumPy 和仓库内数据。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
from scripts.research.local_reliability.adaptive import analyze as a

SOURCE = a.BASE/"paired_pixels.csv.gz"
INDEX = a.BASE/"paired_pixels.json"


WIDTHS = (1, 3, 5, 9, 17, 33, 65, 128)
FIELDS = ("amplitude", "squared")


def scale_errors(x, output, widths=WIDTHS):
    """全图滑动有效窗口。在每个样本的同一组空间中心比较线性幅度与归一化平方幅度。"""
    if x.shape != output.shape or x.ndim != 4 or x.shape[1] != 1:
        raise ValueError("需要尺寸相同的单通道图像")
    u, v = np.asarray(x, np.float64), np.asarray(output, np.float64)
    answer = {}
    for field, residual in zip(FIELDS, (v-u, v*v-u*u), strict=True):
        residual = residual[:, 0]*255.
        table = np.pad(residual.cumsum(1).cumsum(2), ((0,0),(1,0),(1,0)))
        for w in widths:
            if not 1 <= w <= min(x.shape[-2:]):
                raise ValueError("窗口大于当前图像或非正")
            avg = (table[:, w:, w:] - table[:, :-w, w:] - table[:, w:, :-w] + table[:, :-w, :-w])/(w*w)
            answer[f"{field}_{w}"] = np.sqrt((avg*avg).mean((1, 2)))
    return answer


def multiscale(results, weights, verify):
    rows = []
    for (group,name), v in results.items():
        for field in FIELDS:
            for w in WIDTHS:
                k = f"{field}_{w}"
                r = v[k]
                row = dict(group=group, method=name, field=field, width=w, n=a.N, rmse=r.mean())
                for ref in ("raw", "positive120"):
                    baseline = results[group,ref][k]
                    lo,hi = np.quantile(weights@(r-baseline), [.025,.975])
                    row[ref+"_gain_count"] = int((r < baseline).sum())
                    row[ref+"_delta"] = (r-baseline).mean()
                    row[ref+"_lo"] = lo
                    row[ref+"_hi"] = hi
                rows.append(row)
    a.save_or_check("multiscale", rows, verify)
    print("multiscale", len(rows), "verified" if verify else "saved")


def geometry(x, y, clean_result, attacked_result):
    """每幅图分别计量。所有图均为 [0,1] 的单通道线性幅度。"""
    if x.ndim != 4 or x.shape[1] != 1 or not all(
            v.shape == x.shape and np.isfinite(v).all() and v.min() >= 0. and v.max() <= 1.
            for v in (x, y, clean_result, attacked_result)):
        raise ValueError("需要配对的有限单通道图像")
    b, c, delta = [(left.astype(np.float64)-right)*255 for left, right in
                   [(clean_result, x), (attacked_result, clean_result), (y, x)]]
    m = lambda v: v.reshape(len(x), -1).mean(1)
    e = b+c
    # 以干净原片最亮 1% 为参照，只用于事后分析。并列都算亮像素。
    data = x.reshape(len(x), -1)
    k = max(1, round(.01*data.shape[1]))
    bright = x >= np.partition(data, -k, axis=1)[:, -k, None, None, None]
    result = dict(clean_mse=m(b*b), response_mse=m(c*c), interaction=2*m(b*c), mse=m(e*e),
                  input_mse=m(delta*delta), dot=m(delta*c), bright=m(bright),
                  bright_mse=m(e*e*bright), rest_mse=m(e*e*~bright))
    np.testing.assert_allclose(result["mse"], result["clean_mse"]+result["response_mse"]+result["interaction"],
                               atol=1.e-9, rtol=1.e-12)
    return result


def export():
    from scripts.research.local_reliability.adaptive import export as out, holdout as h
    record = json.loads((a.BASE/"protocol.json").read_text(encoding="utf-8"))
    spec = record["identity"]
    opts = spec["opts"]
    folder, batch = root/opts["output"], opts["batch"]
    rows = []
    for key in opts["retained_routes"][1:]:
        for j in range(a.N//batch):
            base = h.load(folder, spec, "clean", j)
            group = h.load(folder, spec, key, j)
            if base["field"] != group["field"] or base["field"] != record["field_sha256"][j]:
                raise ValueError("配对随机场有差异")
            for method in opts["previews"]:
                x, y, gx, gy = [record_["images"][k].numpy() for record_, k in
                                [(base,"raw"), (group,"raw"), (base,method), (group,method)]]
                vals = geometry(x, y, gx, gy)
                vals.update(scale_errors(x, gy))
                for i in range(len(x)):
                    rows.append(dict(group=key, method=method, index=j*batch+i,
                                **{name:format(v[i], ".15g") for name,v in vals.items()}))
    out.write_compressed(SOURCE, rows)
    out.atomic_json(INDEX, dict(protocol=record["protocol_sha256"], n=len(rows),
                             sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()))


def records():
    profile = json.loads((a.BASE/"protocol.json").read_text(encoding="utf-8"))
    opts = profile["identity"]["opts"]
    info = json.loads(INDEX.read_text(encoding="utf-8"))
    keys = opts["retained_routes"][1:]
    methods = opts["previews"]
    if (profile["protocol_sha256"] != info["protocol"] or
            hashlib.sha256(SOURCE.read_bytes()).hexdigest() != info["sha256"]):
        raise ValueError("配对表或协议不一致")
    with gzip.open(SOURCE, "rt", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    if len(all_rows) != info["n"] or len(all_rows) != len(keys)*len(methods)*a.N:
        raise ValueError("行数有误")
    for group in keys:
        for name in methods:
            subset = [r for r in all_rows if r["group"] == group and r["method"] == name]
            if [int(r["index"]) for r in subset] != list(range(a.N)):
                raise ValueError("原片编号有误")
            yield group, name, {k:np.array([float(r[k]) for r in subset])
                                for k in subset[0] if k not in ("group", "method", "index")}


def summarize(verify):
    labels, _, _, readers, preds, scores, flags = a.read()
    weights = a.samples(labels)
    rows = []
    scales = {}
    for group, name, v in records():
        scales[group,name] = {k:v.pop(k) for k in [f"{f}_{w}" for f in FIELDS for w in WIDTHS]}
        np.testing.assert_allclose(scales[group,name]["amplitude_1"], np.sqrt(v["mse"]), atol=1.e-9, rtol=0.)
        source = readers.index(group.split("/")[0])
        rmse = a.QUALITY.index("rmse")
        for measure, key, method in [("mse",group,name), ("clean_mse","clean",name), ("input_mse",group,"raw")]:
            np.testing.assert_allclose(np.sqrt(v[measure]), scores[key,method][:,rmse], atol=2.e-5, rtol=0.)
        np.testing.assert_allclose(v["mse"], v["clean_mse"]+v["response_mse"]+v["interaction"],
                                   atol=1.e-9, rtol=1.e-12)
        np.testing.assert_allclose(v["mse"], v["bright_mse"]+v["rest_mse"], atol=1.e-9, rtol=1.e-12)
        masks = {"all":np.ones_like(labels, dtype=bool)}
        if name == "adaptive":
            same = flags["clean"] == flags[group]
            masks.update(unchanged=same, changed=~same)
        pred, clean_pred = preds[group,name][:,source], preds["clean",name][:,source]
        for part, pick in masks.items():
            if not pick.any():
                continue
            means = {k:float(y[pick].mean()) for k,y in v.items()}
            total = means["mse"]
            values = dict(group=group, method=name, part=part, n=int(pick.sum()),
                          class_changed=int(((pred != clean_pred)&pick).sum()),
                          broken=int(((pred != labels)&(clean_pred == labels)&pick).sum()),
                          fixed=int(((pred == labels)&(clean_pred != labels)&pick).sum()),
                          **means, total_rms=total**.5, clean_rms=means["clean_mse"]**.5,
                          response_rms=means["response_mse"]**.5, input_rms=means["input_mse"]**.5,
                          clean_ratio=means["clean_mse"]/total, projection=means["dot"]/means["input_mse"],
                          bright_fraction=means["bright_mse"]/total,
                          bright_rms=(means["bright_mse"]/means["bright"])**.5,
                          rest_rms=(means["rest_mse"]/(1.-means["bright"]))**.5)
            if part == "all":
                def bounds(left, right):
                    return np.quantile((weights@v[left])/(weights@v[right]), [.025,.975])
                values["ratio_lo"], values["ratio_hi"] = bounds("clean_mse","mse")
                values["projection_lo"], values["projection_hi"] = bounds("dot","input_mse")
            else:
                for k in ("ratio_lo","ratio_hi","projection_lo","projection_hi"):
                    values[k] = ""
            rows.append(values)
    multiscale(scales, weights, verify)
    a.save_or_check("decomposition", rows, verify)
    print("decomposition",len(rows),"verified" if verify else "saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    summarize(args.verify)
