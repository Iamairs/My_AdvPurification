"""只用已提交的逐图表重算留出结果和区间。需 NumPy，无需权重、CUDA 和本地数据集。"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[4]/"docs/research/local_reliability/adaptive/holdout"
QUALITY = ("ssim", "rmse", "bright_iou", "edge_cos", "local_sd", "sd_error", "local_mean_error", "change")
MEASURES = ("accuracy", "others", "all_four", *QUALITY)
PRIMARY = "resnet18/three"
ALL = "seven_conditions"
CONTROLS = [
    ("local120", "positive120"), ("adaptive", "positive120"), ("adaptive", "local120"),
    ("adaptive", "local60"), ("adaptive", "positive60"), ("adaptive", "gate_positive"),
    ("adaptive", "amplitude_only"), ("adaptive", "no_floor"), ("adaptive", "plain120"),
    ("local120", "mean120"), ("local120", "contrast120"), ("local120", "unscaled120"),
    ("local120", "uniform120"), ("local120", "shift120"), ("contrast120", "mean120"),
    ("local60", "positive60"), ("mean120", "positive120"), ("positive120", "plain120"),
    ("positive60", "positive120"), ("gate_positive", "positive120"), ("gate20_120", "positive120"),
    ("local120", "mirror120"), ("adaptive", "positive20"), ("adaptive", "raw"),
    # 结果导出后补列的两个对照，仅作描述，未用它们筛选模拟结果。
    ("contrast120", "positive120"), ("adaptive", "contrast120"),
]
GATES = {"adaptive": ("local60", "local120"), "gate_positive": ("positive60", "positive120"),
         "gate20_120": ("positive20", "positive120")}
N = 200


def digest(item):
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def samples(labels, seed=50033, n=10000):
    rng = np.random.default_rng(seed)
    chunks = []
    for k in np.unique(labels):
        pool = np.where(labels == k)[0]
        chunks.append(rng.choice(pool, (n, len(pool)), replace=True))
    index = np.hstack(chunks)+len(labels)*np.arange(n)[:, None]
    return np.bincount(index.ravel(), minlength=n*len(labels)).reshape(n, -1)/len(labels)


def save_or_check(name, rows, verify, *, base=BASE):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: round(float(x)+0., 8) if isinstance(x, (np.floating, float)) else x
                         for key, x in row.items()})
    path = base/(name+".csv")
    if verify:
        with path.open("r", encoding="utf-8", newline="") as other:
            original = list(csv.DictReader(other))
        copy = list(csv.DictReader(io.StringIO(stream.getvalue())))
        if len(original) != len(copy):
            raise ValueError((name, "行数错误"))
        for j, (ref, rec) in enumerate(zip(original, copy, strict=True)):
            if ref.keys() != rec.keys():
                raise ValueError((name, "列名错误"))
            for key, x in ref.items():
                if rec[key] != x and not abs(float(x)-float(rec[key])) <= 1.1e-8:
                    raise ValueError((name, j, key, x, rec[key]))
    else:
        path.write_text(stream.getvalue(), encoding="utf-8", newline="\n")


def read():
    protocol = json.loads((BASE/"protocol.json").read_text(encoding="utf-8"))
    spec = protocol["identity"]
    meta, opts = spec["cohort"], spec["opts"]
    labels = np.asarray(meta["labels"])
    methods, groups = spec["methods"], opts["routes"]
    readers = meta["reader_order"]
    if (digest(spec) != protocol["protocol_sha256"] or len(set(meta["ids"])) != N
            or not np.array_equal(labels, np.tile(np.arange(10), 20))
            or not digest(meta["ids"]) == meta["ids_sha256"] == opts["ids_sha256"]
            or len(set(protocol["field_sha256"])) != 20 or len(set(groups)) != 8
            or readers != ["resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16"]):
        raise ValueError("原片、读者顺序、版本或随机场不一致")
    earlier = json.loads((BASE.parents[1]/"results/test/protocol.json").read_text(encoding="utf-8"))["meta"]
    second = BASE.parents[2]/"diffpure/mstar_linear/cross_attack/results/protocol.json"
    previous = json.loads(second.read_text(encoding="utf-8"))
    first = protocol["excluded_sample200"]
    prior = [first, previous["ids"], earlier["ids"]]
    if (len(set(first+previous["ids"]+earlier["ids"]+meta["ids"])) != 4*N
            or [digest(ids) for ids in prior] != meta["excluded"]
            or digest(first) != previous["excluded_sample"] or digest(previous["ids"]) != previous["test_ids"]
            or meta["weight"] != earlier["weights"][opts["prior"]] or meta["readers"] != earlier["readers"]):
        raise ValueError("历史 ID 重复或权重被替换")
    for group in groups:
        audit = protocol["replay"][group]
        if audit["max_abs"] > 5.e-5 or audit["label_diff"] or audit["replayed"] != 10:
            raise ValueError(("验证失败", group))
    preds, measures = {}, {}
    path = BASE/"per_image.csv.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["table_sha256"]:
        raise ValueError("逐图文件不一致")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["group"], row["method"]
            idx = int(row["index"])
            pred = list(map(int, row["predictions"].split("|")))
            if (key[0] not in groups or key[1] not in methods or not 0 <= idx < N or int(row["label"]) != labels[idx]
                    or len(pred) != 4 or min(pred) < 0 or max(pred) >= 10):
                raise ValueError(row)
            if key not in preds:
                preds[key] = np.full((N, 4), -1)
                measures[key] = np.full((N, len(QUALITY)), np.nan)
            if preds[key][idx, 0] >= 0:
                raise ValueError("重复原片")
            preds[key][idx] = pred
            measures[key][idx] = [float(row[k]) for k in QUALITY]
    if (len(preds) != len(methods)*len(groups) or any(np.any(x < 0) for x in preds.values())
            or any(not np.isfinite(x).all() for x in measures.values())
            or len(preds)*N != protocol["per_image_count"]):
        raise ValueError("不完整的逐图数据")
    with (BASE/"signals.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != N*len(groups) or digest(rows) != protocol["signals_sha256"]:
        raise ValueError("选档信号有更改")
    flags = {}
    for group in groups:
        signals = [r for r in rows if r["group"] == group]
        if [int(r["index"]) for r in signals] != list(range(N)):
            raise ValueError("选档顺序不一致")
        signal, variation, high = (np.array([float(r[k]) for r in signals])
                                   for k in ("signal", "variation", "high"))
        above, weak = signal > opts["calibration_rms255"], signal < variation
        if not np.isfinite([signal, variation, high]).all() or not np.array_equal(above & weak, high):
            raise ValueError("无法重放选档")
        flags[group] = high.astype(bool)
        for name, (lo, hi) in {**GATES, "no_floor": GATES["adaptive"], "amplitude_only": GATES["adaptive"]}.items():
            mask = {"amplitude_only": above, "no_floor": weak}.get(name, flags[group])[:, None]
            for table in (preds, measures):
                chosen = np.where(mask, table[group, hi], table[group, lo])
                np.testing.assert_allclose(table[group, name], chosen, rtol=0., atol=1.e-6)
        if group != "clean":
            src = readers.index(group.split("/")[0])
            if (preds[group, "raw"][:, src] == labels).sum() != meta["archives"][group]["cached_correct"]:
                raise ValueError("攻击原始正确数变化")
    return labels, methods, groups, readers, preds, measures, flags


def effects(mat, weights):
    bounds = np.quantile(weights@mat, [.025, .975], axis=0)
    values = {}
    for j, key in enumerate(MEASURES):
        values[key] = mat[:, j].mean()
        values[key+"_lo"] = bounds[0, j]
        values[key+"_hi"] = bounds[1, j]
    return values


def gain_auc(win, mask):
    if not win.any() or win.all():
        return ""
    return .5+.5*(mask[win].mean()-mask[~win].mean())


def main(verify):
    labels, methods, groups, readers, preds, measures, flags = read()
    weights = samples(labels)
    summaries, clean, pairs, selection = [], [], [], []
    good = {key: val == labels[:, None] for key, val in preds.items()}
    for name in methods:
        for i, reader in enumerate(readers):
            raw = good["clean", "raw"][:, i]
            now = good["clean", name][:, i]
            clean.append(dict(method=name, reader=reader, n=N, original=int(raw.sum()),
                              final=int(now.sum()), broken=int((raw & ~now).sum()), fixed=int((~raw & now).sum())))
    # 多组均值始终以相同原片为重采样单位。
    sections = {g: [g] for g in groups}
    sections.update({PRIMARY: groups[1:4], ALL: groups[1:]})
    for group, keys in sections.items():
        origins = [readers.index(key.split("/")[0]) if key != "clean" else 0 for key in keys]
        def stack(name):
            matrices = []
            for key, source in zip(keys, origins, strict=True):
                hits = good[key, name]
                h = hits[:, source]
                matrices.append(np.column_stack((h, (hits.sum(1)-h)/3., hits.all(1), measures[key, name])))
            return np.stack(matrices)
        info = {name: stack(name) for name in methods}
        raw = info["raw"][:, :, 0].astype(bool)
        originally = np.stack([good["clean", "raw"][:, src] for src in origins])
        eligible = originally & ~raw
        for name, matrix in info.items():
            hits = matrix[:, :, 0].astype(bool)
            restored = eligible & hits
            better = (matrix[:, :, 4] < info["raw"][:, :, 4])
            all_metrics = better & (matrix[:, :, 3] > info["raw"][:, :, 3]) & (
                matrix[:, :, 5] > info["raw"][:, :, 5]) & (matrix[:, :, 6] > info["raw"][:, :, 6])
            summaries.append(dict(group=group, method=name, n_ids=N, draws=len(keys), correct=int(hits.sum()),
                      broken=int((raw & ~hits).sum()), fixed=int((~raw & hits).sum()), eligible=int(eligible.sum()),
                      recovered=int(restored.sum()), recovered_rmse=int((restored & better).sum()),
                      recovered_all=int((restored & all_metrics).sum()),
                      **dict(zip(MEASURES, matrix.mean((0, 1)), strict=True)),
                      **dict(zip(readers, np.stack([good[key, name] for key in keys]).mean((0, 1)), strict=True))))
        for left, right in CONTROLS:
            dif = info[left]-info[right]
            delta = effects(dif.mean(0), weights)
            # 抵消不同 BLAS 实现末位舍入的影响，恰为 -3 个百分点时不通过。
            passes = round(float(delta["accuracy_lo"]), 12) > -.03 and delta["ssim_lo"] > 0. and delta["rmse_hi"] < 0.
            pairs.append(dict(group=group, left=left, right=right, n_ids=N, draws=len(keys),
                              wins=int((dif[:, :, 0] > 0).sum()), losses=int((dif[:, :, 0] < 0).sum()),
                              unique_wins=int((dif[:, :, 0] > 0).any(0).sum()),
                              improved_quality=int(((dif[:, :, 3] > 0) & (dif[:, :, 4] < 0)).sum()),
                              passes=int(passes), **delta))
        mask = np.stack([flags[key] for key in keys])
        for name, (lo, hi) in GATES.items():
            diff = info[hi]-info[lo]
            expected = info[lo]+mask.mean(1)[:, None, None]*diff
            gain = (info[name]-expected).mean(0)
            win, loss = diff[:, :, 0] > 0., diff[:, :, 0] < 0.
            delta = effects(gain, weights)
            # Accuracy also gets an interval with allocation fractions re-estimated in each draw.
            c = diff[:, :, 0].T
            frequency = weights@mask.T
            boot = (weights@(mask.T*c)-frequency*(weights@c)).mean(1)
            low, high = np.quantile(boot, [.025, .975])
            selection.append(dict(group=group, method=name, n_ids=N, draws=len(keys), strong=int(mask.sum()),
                                  beneficial=int(win.sum()), harmful=int(loss.sum()), captured=int((mask & win).sum()),
                                  paid=int((mask & loss).sum()), oracle=int(np.maximum(info[lo][:,:,0], info[hi][:,:,0]).sum()),
                                  chosen=int(info[name][:,:,0].sum()), random_correct=expected[:,:,0].sum(),
                                  gain_lo=low, gain_hi=high, balanced=gain_auc(win, mask) if len(keys) == 1 else "",
                                  **delta))
    for name, results in [("summary", summaries), ("paired", pairs), ("clean", clean), ("selection", selection)]:
        save_or_check(name, results, verify)
        print(name, len(results), "verified" if verify else "saved")
    for line in summaries:
        if line["group"] in (PRIMARY, ALL) and line["method"] in ("raw", "positive120", "local120", "adaptive"):
            print(line["group"], line["method"], line["correct"], round(line["rmse"], 3), round(line["ssim"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
