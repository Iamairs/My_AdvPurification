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


def check_summaries(directory, size, groups, values, correct, wins):
    num_pairs = 0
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
    return num_pairs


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
        num_pairs += check_summaries(directory, size, groups, values, correct, wins)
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


def check_sources():
    first = json.loads((DATA/"test/protocol.json").read_text(encoding="utf-8"))
    sources = json.loads((DATA/"source_check/protocol.json").read_text(encoding="utf-8"))
    strength = json.loads((DATA/"strength/protocol.json").read_text(encoding="utf-8"))
    order = first["order"]
    target = first["meta"]["labels"]
    if (sources["identity"]["cohort"] != first["protocol_sha256"] or sources["reader_order"] != order
            or strength["identity"]["source_check"] != sources["protocol_sha256"]
            or sources["identity"]["ids"] != digest(first["meta"]["ids"])
            or sources["identity"]["archive"]["attack"] != first["archives"]["resnet18/pgd_8_255"]["attack"]):
        raise ValueError("两个攻击来源无法对齐")
    original = {int(row["index"]): tuple(map(int, row["predictions"].split("|")))
                for row in rows(DATA/"test/per_image.csv.gz") if row["method"] == "raw" and row["group"] == "clean"}
    cache = {}
    for name, meta, method in [("source_check", sources, "method"), ("strength", strength, "name")]:
        if digest(meta["identity"]) != meta["protocol_sha256"]:
            raise ValueError(name)
        table = {}
        for r in rows(DATA/name/"per_image.csv"):
            group = (r["source"], r[method])
            idx = int(r["index"])
            pred = tuple(map(int, r["predictions"].split("|")))
            if (r["source"] not in order or not 0 <= idx < len(target) or int(r["label"]) != target[idx]
                    or len(pred) != len(order) or min(pred) < 0 or max(pred) > 9):
                raise ValueError(r)
            entry = table.setdefault(group, {})
            if idx in entry:
                raise ValueError("索引重复")
            if cache.setdefault((group, idx), pred) != pred:
                raise ValueError("跨来源报告中的重叠方案预测不一致")
            entry[idx] = (pred, r)
        outcomes = {}
        for row in rows(DATA/name/"summary.csv"):
            key = (row["source"], row[method])
            items = table[key]
            if sorted(items) != list(range(len(target))):
                raise ValueError(key)
            for j, reader in enumerate(order):
                valid = [items[i][0][j] == label for i, label in enumerate(target)]
                expect((key, reader), sum(valid), int(row[reader]))
                if reader == key[0]:
                    outcomes[key] = valid
                    expect(key, sum(valid), int(row["correct"]))
                    expect(key, sum(valid)/len(valid), float(row["accuracy"]), 1.e-7)
            if name == "strength":
                j = order.index(key[0])
                clean = [int(items[i][1]["clean_predictions"].split("|")[j]) == label
                         for i, label in enumerate(target)]
                was_good = [original[i][j] == label for i, label in enumerate(target)]
                expect(key, sum(clean), int(row["clean"]))
                expect(key, sum(a and not b for a, b in zip(was_good, clean)), int(row["broken"]))
                recovered = sum(was_good[i] and outcomes[key][i] and cache[((key[0], "raw"), i)][j] != label
                                for i, label in enumerate(target))
                expect(key, recovered, int(row["recovered"]))
                expect(key, sum(float(x[1]["projection"]) for x in items.values())/len(items),
                       float(row["projection"]), 1.e-7)
            for k in SCALARS:
                expect((key, k), sum(float(x[1][k]) for x in items.values())/len(items), float(row[k]), 1.e-7)
        for row in rows(DATA/name/"paired.csv"):
            a, b = [outcomes[row["source"], row[k]] for k in ("left", "right")]
            expect(name, int(row["wins"]), sum(i > j for i, j in zip(a, b)))
            expect(name, int(row["losses"]), sum(i < j for i, j in zip(a, b)))
            expect(name, float(row["accuracy"]), (sum(a)-sum(b))/len(a), 1.e-7)
        print(name, len(outcomes), "个来源和处理组合，含已核验的重复基线")
    check_wide(first, strength, table)


def check_wide(first, strength, repeated):
    directory = DATA/"wide"
    meta = json.loads((directory/"protocol.json").read_text(encoding="utf-8"))
    spec = meta["identity"]
    if (digest(spec) != meta["protocol_sha256"] or meta["readers"] != first["order"]
            or spec["first"] != first["protocol_sha256"] or spec["previous"] != strength["protocol_sha256"]
            or spec["ids"] != digest(first["meta"]["ids"]) or spec["seed"] != first["meta"]["seed"]
            or spec["groups"] != list(first["meta"]["inputs"])
            or spec["plan"] != strength["identity"]["plans"]["wide120"]):
        raise ValueError("三攻击复核的起点、权重或输入身份不一致")
    groups = ["clean", "pgd", "fgsm", "autoattack"]
    methods = ("direct120", "positive", "wide120")
    labels = first["meta"]["labels"]
    size = len(labels)
    values, earlier = {}, {}

    def add(name, group, i, row):
        pred = tuple(map(int, row["predictions"].split("|")))
        if (group not in groups or not 0 <= i < size or int(row["label"]) != labels[i]
                or len(pred) != len(first["order"]) or min(pred) < 0 or max(pred) > 9):
            raise ValueError(row)
        entry = values.setdefault((name, group), {})
        if i in entry:
            raise ValueError("重复三攻击记录")
        entry[i] = (tuple(v == labels[i] for v in pred), tuple(float(row[k]) for k in SCALARS))

    for row in rows(DATA/"test/per_image.csv.gz"):
        name, group, i = row["method"], row["group"], int(row["index"])
        if name == "raw":
            add(name, group, i, row)
        elif name in methods:
            earlier[name, group, i] = row
    for row in rows(directory/"per_image.csv"):
        name, group, i = row["variant"], row["group"], int(row["index"])
        if name not in methods:
            raise ValueError(name)
        add(name, group, i, row)
        refs = []
        if name != "wide120":
            refs.append(earlier[name, group, i])
        if group in ("clean", "pgd"):
            ref = repeated["resnet18", name][i][1]
            if group == "pgd":
                refs.append(ref)
            elif row["predictions"] != ref["clean_predictions"]:
                raise ValueError("干净图预测与起点实验不一致")
        for ref in refs:
            if ref["predictions"] != row["predictions"]:
                raise ValueError("重复基线的分类不一致")
            for k in SCALARS:
                expect((name, group, i, k), float(ref[k]), float(row[k]), 1.e-7)
    wins = {}
    n_pairs = check_summaries(directory, size, groups, values, {}, wins)
    if set(wins) != {(name, g) for name in methods for g in [*groups, "attack_mean"]}:
        raise ValueError("三攻击复核缺少分组")
    expect("配对数", n_pairs, 2*(len(groups)+1))
    for row in rows(directory/"decomposition.csv"):
        name, group = row["variant"], row["group"]
        if group == "vit_pgd":
            errors = [float(r["rmse"]) for _, r in repeated["vit_tiny_patch16", name].values()]
        else:
            selected = groups[1:] if group == "attack_mean" else [group]
            errors = [v[1][1] for g in selected for v in values[name, g].values()]
        expect((name, group), len(errors), int(row["n"]))
        expect((name, group, "MSE"), sum(v*v for v in errors)/len(errors), float(row["total"]), 1.e-4)
        expect((name, group, "clean"), sum(v[1][1]**2 for v in values[name, "clean"].values())/size,
               float(row["clean_cost"]), 1.e-4)
        expect((name, group), float(row["total"]), sum(float(row[k]) for k in
               ("clean_cost", "response_cost", "interaction")), 5.e-8)
        expect((name, group), float(row["total_valid"]),
               float(row["axis_valid"])+float(row["off_axis_valid"]), 5.e-8)
    unique, higher, lower = set(), 0, 0
    for group in groups[1:]:
        for i in range(size):
            a, b = (values[name, group][i] for name in ("wide120", "direct120"))
            if a[0][0] and not b[0][0]:
                unique.add(i)
            higher += a[1][1] > b[1][1]
            lower += a[1][0] < b[1][0]
    print("wide", size*len(groups)*len(methods), "条逐图记录", n_pairs, "个配对比较",
          len(unique), "张不同原片有判别改善", higher, "次 RMSE 增大", lower, "次 SSIM 降低")


if __name__ == "__main__":
    check("pilot")
    check("test")
    check_sources()
