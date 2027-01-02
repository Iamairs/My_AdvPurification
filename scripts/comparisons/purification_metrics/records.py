"""Read the named Git objects directly. No images, checkpoints or inference needed."""

from __future__ import annotations

import csv
import io
import json
import math
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "comparisons" / "purification_metrics"
PAIR = "382ca99125aea07b5fdf14d6d42086c2a199a4c9"
MIMIC = "15529b3b1003b3b9f006bf63cc00c12212941c5a"
SAR = "23e18a86b2cdf7a44772c08a13e3305cd20b3c25"
LOCAL = "9234d1c312d70ef7d5da6be4a3b1bfdad00bb49d"
LAYER = "f5d8628c7a895ddc82c6790b639295beaaeefdd2"
AGDM = "b9459c96fdc949634e32323fdbcf84bd6aa3b287"
EARLY = "222927e512dc0eef31b4d3b3128f1e6c972fd901"
BASE = "db043fa00739c55ab90e5b6907571b21fa280e06"
REGION = "3def439b9770705c4679cbaba5867946edb731a9"
REPO = "https://github.com/Iamairs/My_AdvPurification/blob/"
PD = "diffpure/paired_displacement/"
CIFAR = "CIFAR-10"
LINEAR = "MSTAR 线性版"
OLD = "MSTAR 旧版 sqrt v3"
RN = "ResNet-18"
READERS = {
    "resnet18": RN,
    "mobilenetv2": "MobileNetV2",
    "shufflenetv2": "ShuffleNetV2",
    "mobilenet_v1": "MobileNet-v1",
    "vgg19": "VGG-19",
    "vit_tiny_patch16": "ViT-Tiny",
}
PG = "PGD-100 CE、margin · 8/255"
TRI = "PGD-20、FGSM、AA · 8/255"
PGD = "PGD-20 · 8/255"
TRI_KEYS = ("pgd_8_255", "fgsm_8_255", "autoattack_8_255")
PG_KEYS = ("pgd_ce_exact", "pgd_margin_exact")

# Percent columns use percentage points internally. Excel stores these as fractions.
FIELDS = {
    "block": "对照组",
    "method": "方案",
    "guide": "引导或校正",
    "adv": "受扰准确率",
    "clean": "干净准确率",
    "rmse": "RMSE ↓",
    "ssim": "SSIM ↑",
    "joint_rate": "联合成功率",
    "joint": "联合成功",
    "eligible": "可判回",
    "reader": "读图模型",
    "output": "判别依据",
    "ds": "数据版本",
    "kind": "记录类型",
    "miss": "干净误改",
    "initial": "干净原对",
    "ok": "受扰判对",
    "n": "受扰判次",
    "cohort": "原图批次",
    "ids": "原图数",
    "attacks": "攻击条件",
    "ce": "PGD100-CE",
    "margin": "PGD100-margin",
    "pgd": "PGD-20",
    "fgsm": "FGSM",
    "aa": "AutoAttack",
    "ten": "PGD-10",
    "rand": "AA-rand",
    "recovered": "判回",
    "strict": "严格联合",
    "edge": "边缘余弦",
    "iou": "亮点 IoU",
    "clean_n": "干净判次",
    "clean_ok": "干净判对",
    "note": "统计说明",
    "key": "原表索引",
    "url": "来源",
}
PERCENT = {"adv", "clean", "joint_rate", "ce", "margin", "pgd", "fgsm", "aa", "ten", "rand"}
FLOATS = PERCENT | {"rmse", "ssim", "edge", "iou"}
COUNTS = {
    "joint",
    "eligible",
    "miss",
    "initial",
    "ok",
    "n",
    "ids",
    "recovered",
    "strict",
    "clean_n",
    "clean_ok",
}


@lru_cache(None)
def read(ref, file):
    """Paths below docs/research unless an explicit docs/ path is supplied."""
    path = file if file.startswith("docs/") else "docs/research/" + file
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT).decode("utf-8-sig")


@lru_cache(None)
def table(ref, file):
    return list(csv.DictReader(io.StringIO(read(ref, file))))


def meta(ref, file):
    return json.loads(read(ref, file))


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def index(rows, *keys):
    groups = group(rows, *keys)
    for k, v in groups.items():
        if len(v) != 1:
            raise ValueError(f"{keys}: ambiguous row {k}")
    return {k: v[0] for k, v in groups.items()}


def pct(ok, total):
    return 100 * int(ok) / int(total) if int(total) else None


def avg(rows, k):
    return mean(float(r[k]) for r in rows) if all(r.get(k, "") != "" for r in rows) else None


def images(row):
    return dict(
        rmse=row.get("rmse"),
        ssim=row.get("ssim"),
        edge=row.get("edge_cos", row.get("edge")),
        iou=row.get("bright_iou", row.get("iou")),
    )


def attacks_by_count(rates):
    keys = PG_KEYS if set(rates) == set(PG_KEYS) else TRI_KEYS
    if set(rates) != set(keys):
        raise ValueError(f"Unknown attack group: {list(rates)}")
    labels = ["ce", "margin"] if keys == PG_KEYS else ["pgd", "fgsm", "aa"]
    return dict(zip(labels, (pct(*rates[k]) for k in keys)))


def record(
    ref,
    file,
    key,
    *,
    block,
    method,
    ds,
    cohort,
    attacks,
    ids=200,
    guide="—",
    reader=RN,
    output="图像",
    kind="固定输入",
    note="",
    **values,
):
    path = file if file.startswith("docs/") else "docs/research/" + file
    read(ref, file)  # fail if the reference is missing
    url = REPO + ref + "/" + quote(path, safe="/")
    row = dict(
        block=block,
        method=method,
        guide=guide,
        reader=reader,
        output=output,
        kind=kind,
        ds=ds,
        cohort=cohort,
        attacks=attacks,
        ids=ids,
        note=note,
        key=key,
        url=url,
        **values,
    )
    if set(row) - FIELDS.keys():
        raise ValueError(set(row) - FIELDS.keys())
    for k in COUNTS | FLOATS:
        v = row.get(k)
        if v is None or v == "":
            row[k] = None
        elif k in COUNTS:
            if not (float(v).is_integer() and float(v) >= 0):
                raise ValueError((k, v, key))
            row[k] = int(float(v))
        else:
            row[k] = float(v)
            if not math.isfinite(row[k]):
                raise ValueError((k, key))
    for k, numerator, denominator in [
        ("adv", "ok", "n"),
        ("clean", "clean_ok", "clean_n"),
        ("joint_rate", "joint", "eligible"),
    ]:
        if row[numerator] is not None and row[denominator]:
            computed = pct(row[numerator], row[denominator])
            if row[k] is not None and abs(row[k] - computed) > 0.0051:
                raise ValueError((key, k, row[k], computed))
            row[k] = computed
    for a, b in [
        ("strict", "joint"),
        ("joint", "recovered"),
        ("joint", "eligible"),
        ("recovered", "eligible"),
        ("recovered", "ok"),
        ("eligible", "n"),
        ("miss", "initial"),
        ("initial", "clean_n"),
    ]:
        if row[a] is not None and row[b] is not None and row[a] > row[b]:
            raise ValueError((block, key, a, b, row[a], row[b]))
    for k in PERCENT:
        if row[k] is not None and not 0 <= row[k] <= 100:
            raise ValueError((key, k, row[k]))
    if row["adv"] is None and row["clean"] is None:
        raise ValueError(("missing accuracy", key))
    for parts in (["ce", "margin"], ["pgd", "fgsm", "aa"]):
        if all(row[k] is not None for k in parts):
            if abs(mean(row[k] for k in parts) - row["adv"]) > 0.011:
                raise ValueError(("attack average", key, row["adv"], [row[k] for k in parts]))
    return {k: row.get(k) for k in FIELDS}
