"""用已提交的逐图记录检查留出之后的 40 原片探索，不需要运行模型。"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


BASE = Path(__file__).resolve().parents[4]/"docs/research/local_reliability/adaptive"
GROUPS = ["pgd","vit_pgd","pgd4","vit4"]
READERS = ["resnet18","mobilenet_v1","vgg19","vit_tiny_patch16"]


def load(name):
    return json.loads((BASE/name).read_text(encoding="utf-8"))


def hash_json(info):
    text = json.dumps(info, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rows(path):
    with (BASE/path).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def check(stage, groups, count):
    meta = load(stage+"/protocol.json")
    if (meta["contrast"] != hash_json(load("contrast/protocol.json")) or
            meta["seed"] != 101010 or meta["groups"] != groups or meta["readers"] != READERS
            or not meta["exploratory"]):
        raise ValueError("对照组或旧实验配置有变化")
    stored = rows(stage+"/summary.csv")
    table = rows(stage+"/per_image.csv")
    data = {}
    for entry in table:
        data.setdefault((entry["group"],entry["method"]), []).append(entry)
    expected = {(item["group"],item["method"]) for item in stored}
    if (expected != set(data) or len(stored) != len(expected) or len(stored) != len(groups)*count
            or any(len({m for g,m in data if g == k}) != count for k in groups)):
        raise ValueError("缺失、重复或额外的组")
    for summary in stored:
        key = summary["group"], summary["method"]
        part = data[key]
        if (summary["n"] != "40" or [int(r["index"]) for r in part] != list(range(40))
                or [int(r["label"]) for r in part] != list(range(10))*4):
            raise ValueError(("分母或原片顺序变化", key))
        for j,name in enumerate(READERS):
            correct = sum(int(r["predictions"].split("|")[j]) == int(r["label"]) for r in part)
            if correct != int(summary[name]):
                raise ValueError(("判读不符",key,name))
        for name in set(summary)-set(READERS)-{"group","method","n"}:
            if not abs(mean(float(r[name]) for r in part)-float(summary[name])) <= 1.1e-8:
                raise ValueError(("统计量不符",key,name))
    print(stage,len(stored),"rows,",len(table),"records verified")
    return data


def main():
    old = load("../results/test/protocol.json")["meta"]
    sample = load("screen/protocol.json")
    holdout = load("holdout/protocol.json")["identity"]["cohort"]["ids"]
    if (sample["ids"] != old["ids"][:40] or set(sample["ids"]).intersection(holdout)
            or load("contrast/protocol.json")["previous"] != hash_json(old)):
        raise ValueError("历史开发原片有变化")
    direct = check("direction", ["clean",*GROUPS],21)
    swaps = check("intervention", GROUPS,29)
    trajectory = check("trajectory", ["clean",*GROUPS],36)
    worst = 0.
    for group in GROUPS:
        for prefix, n in (("diffusion",3),("oracle",3),("original",4)):
            arms = [rows for (k,name),rows in swaps.items() if k==group and name.startswith(prefix+"_equal_")]
            if len(arms) != n:
                raise ValueError("干预组有增减")
            for row in zip(*arms,strict=True):
                rms = [float(r["relative_rms"]) for r in row]
                worst = max(worst, max(rms)-min(rms))
        for source, control, method in [(swaps,"diffusion_base","direction_center"),
                                        (swaps,"diffusion_mean","mean_input"),
                                        (swaps,"diffusion_sd","sd_input"),
                                        (trajectory,"high","high"), (trajectory,"contrast","contrast")]:
            for row, ref in zip(source[group,control],direct[group,method],strict=True):
                for k in ("label","predictions","ssim","rmse","bright_iou","edge_cos"):
                    if row[k] != ref[k]:
                        raise ValueError(("重复对照不符",group,control,k))
    if worst > 1.01e-5:
        raise ValueError("能量匹配失败")
    print("max RMS difference",format(worst, ".3g"))


if __name__ == "__main__":
    main()
