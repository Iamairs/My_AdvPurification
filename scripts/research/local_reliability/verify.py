"""仅用仓库中的小表重算逐图计数、原片配对胜负和误差分解，无需权重或 GPU。"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/"docs/research/local_reliability/results"
SCALARS = ("ssim", "rmse", "bright_iou", "edge_cos")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def expect(label, a, b, tol=0.):
    if not abs(a-b) <= tol:
        raise ValueError((label, a, b))


def check(split):
    groups = ["clean", "pgd10"] if split == "pilot" else ["clean", "pgd", "fgsm", "autoattack"]
    size = 100 if split == "pilot" else 200
    dirs = [DATA/(prefix+split) for prefix in ("", "additional_", "coupling_", "brightness_", "fidelity_")]
    meta = json.loads((dirs[0]/"protocol.json").read_text(encoding="utf-8"))["meta"]
    if len(set(meta["ids"])) != size or meta["labels"] != list(range(10))*(size//10):
        raise ValueError("原片身份或顺序错误")
    base = digest(meta)
    values, correct, wins = {}, {}, {}
    count, num_pairs = 0, 0
    for directory in dirs:
        protocol = json.loads((directory/"protocol.json").read_text(encoding="utf-8"))
        identity = protocol.get("identity", protocol.get("meta"))
        if digest(identity) != protocol["protocol_sha256"]:
            raise ValueError(directory)
        if directory != dirs[0]:
            if protocol["readers"] != json.loads((dirs[0]/"protocol.json").read_text(encoding="utf-8"))["order"]:
                raise ValueError("读者顺序不匹配")
            if (protocol["seed"] != meta["seed"] or digest(meta["ids"]) != protocol["ids"]
                    or protocol["groups"] != list(meta["inputs"])):
                raise ValueError("不同样本或随机场")
            if directory != dirs[-1] and identity["first"] != base:
                raise ValueError(directory)
            if directory == dirs[-1] and identity["earlier"] != coupling:
                raise ValueError("保真组的前序身份不匹配")
        if directory == dirs[1]:
            follow = protocol["protocol_sha256"]
            for item in protocol["actual_replay"].values():
                if item["max_abs"] > 5.e-6 or item["prediction_diff"]:
                    raise ValueError(item)
        if directory == dirs[2]:
            coupling = protocol["protocol_sha256"]
            if identity["previous"] != follow:
                raise ValueError("权重组的前序身份不匹配")
        if directory == dirs[3] and identity["source"] != follow:
            raise ValueError("亮度对照身份不匹配")
        if directory == dirs[-1]:
            for item in protocol["audits"].values():
                if item["max_abs"] > 5.e-6 or item["reader_differences"]:
                    raise ValueError(item)
        for item in rows(next(directory.glob("per_image.csv*"))):
            name = item.get("variant") or item["method"]
            key, i = (name, item["group"]), int(item["index"])
            label = int(item["label"])
            pred = tuple(int(k) for k in item["predictions"].split("|"))
            if (label != meta["labels"][i] or key[1] not in groups or not 0 <= i < size
                    or len(pred) != 4 or min(pred) < 0 or max(pred) > 9):
                raise ValueError(item)
            bucket = values.setdefault(key, {})
            if i in bucket:
                raise ValueError("重复逐片记录")
            bucket[i] = (tuple(k == label for k in pred), tuple(float(item[k]) for k in SCALARS))
            count += 1
        for row in rows(directory/"summary.csv"):
            name, group = row["variant"], row["group"]
            selected = groups[1:] if group == "attack_mean" else [group]
            entry = [values[name, k][i] for k in selected for i in range(size)]
            observed = [values["raw", k][i] for k in selected for i in range(size)]
            clean = [values["raw", "clean"][i] for _ in selected for i in range(size)]
            truth = [e[0][0] for e in entry]
            correct[name, group] = truth
            raw_good = [e[0][0] for e in observed]
            was_good = [e[0][0] for e in clean]
            recovered = [a and not b and c for a, b, c in zip(truth, raw_good, was_good)]
            checks = dict(n_ids=size, draws=len(selected), correct=sum(truth), recovered=sum(recovered),
                          broken=sum(b and not a for a, b in zip(truth, raw_good)),
                          fixed=sum(a and not b for a, b in zip(truth, raw_good)),
                          eligible=sum(not b and c for b, c in zip(raw_good, was_good)))
            for k, v in checks.items():
                expect((name, group, k), int(row[k]), v)
            # 小表只保留七位小数。只有四舍五入恰好相等的指标需要放宽计数上界。
            changes = [tuple((b-a if k == "rmse" else a-b) for a, b, k in zip(e[1], raw[1], SCALARS))
                       for e, raw in zip(entry, observed)]
            for k, cond in (("recovered_all", range(4)), ("recovered_rmse", (1,))):
                lower = sum(ok and all(delta[j] > 0. for j in cond) for ok, delta in zip(recovered, changes))
                upper = sum(ok and all(delta[j] >= 0. for j in cond) for ok, delta in zip(recovered, changes))
                if not lower <= int(row[k]) <= upper:
                    raise ValueError((name, group, k, lower, row[k], upper))
            rates = dict(accuracy=sum(truth)/len(entry), others=sum(sum(e[0][1:]) for e in entry)/(3*len(entry)),
                         all_four=sum(all(e[0]) for e in entry)/len(entry))
            for j, k in enumerate(SCALARS):
                rates[k] = sum(e[1][j] for e in entry)/len(entry)
            for k, v in rates.items():
                expect((name, group, k), float(row[k]), v, 1.e-7)
            wins[name, group] = sum(truth)
        for row in rows(directory/"paired.csv"):
            a, b, group = row["left"], row["right"], row["group"]
            l, r = correct[a, group], correct[b, group]
            expect((a, b, group), int(row["wins"]), sum(i > j for i, j in zip(l, r)))
            expect((a, b, group), int(row["losses"]), sum(i < j for i, j in zip(l, r)))
            expect((a, b, group), float(row["accuracy"]), (sum(l)-sum(r))/len(l), 1.e-7)
            num_pairs += 1
    for row in rows(dirs[2]/"decomposition.csv"):
        expect(row["variant"], float(row["total"]), sum(float(row[k]) for k in
               ("clean_cost", "response_cost", "interaction")), 5.e-8)
        if row["axis_valid"]:
            expect(row["variant"], float(row["total_valid"]),
                   float(row["axis_valid"])+float(row["off_axis_valid"]), 5.e-8)
    for row in rows(dirs[2]/"symmetry.csv"):
        expect(row["group"], float(row["both_mse"]), float(row["even_mse"])+float(row["odd_mse"]), 5.e-8)
    names = {name for name, group in wins if group == "attack_mean"}
    expect("逐片分母", count, len(names)*size*len(groups))
    print(split, len(names), "个处理名称", count, "条逐图记录", num_pairs, "个配对比较")


if __name__ == "__main__":
    check("pilot")
    check("test")
