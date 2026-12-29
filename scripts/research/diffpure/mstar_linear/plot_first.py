"""Recount archived decisions and draw the first-prediction study without model inputs."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.research.diffpure.mstar_linear.describe import fonts

DOC = ROOT/"docs/research/diffpure/mstar_linear"
TABLES = DOC/"results/first_geometry"
READERS = ("resnet18", "vgg19", "vit_tiny_patch16")
LABELS = "0123456789"*20


def recount(values):
    if len(values) != len(LABELS) or any(v not in LABELS for v in values):
        raise ValueError("Expected 200 ten-class predictions")
    return sum(p == y for p, y in zip(values, LABELS, strict=True))


def verified():
    reports = {k: json.loads((TABLES/(k+".json")).read_text(encoding="utf-8"))
               for k in ("protocol", "controls", "response", "bias", "sweep")}
    primary = reports["protocol"]
    tables = {}
    for info in reports.values():
        if info.get("original", primary["sha256"]) != primary["sha256"]:
            raise ValueError("Different first study runs")
        for tag, digest in info.get("tables", info.get("checksums", {})).items():
            path = (TABLES/tag).with_suffix(".csv")
            if digest != sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Changed table {path.name}")
            with path.open(encoding="utf-8") as f:
                tables[path.stem] = list(csv.DictReader(f))
    lines = {r["stage"]: r for r in tables["linear"] if r["layer"] == "4"}
    for stage, row in lines.items():
        for key in ("pgd", "clean"):
            for field, prefix in (("decisions", ""), ("original_head", "original_")):
                if recount(primary[field][stage][key]) != int(row[prefix+key]):
                    raise ValueError("Original or refitted classification mismatch")
    for row in tables["controls"]:
        pred = reports["controls"]["decisions"][row["stage"]]
        query = pred[row["query"]]
        if (recount(query) != int(row["correct"]) or recount(pred["clean"]) != int(row["clean"])
                or sum(x == y for x, y in zip(query, pred["clean"], strict=True)) != int(row["same"])):
            raise ValueError("Prediction or agreement mismatch")
    for row in tables["bias"]:
        pred = reports["bias"]["decisions"][row["source"]][row["method"]]
        if any(int(row[k]) != recount(pred[k]) for k in READERS):
            raise ValueError("Image classification mismatch")
        if int(row["all_correct"]) != sum(all(pred[k][i] == y for k in READERS) for i, y in enumerate(LABELS)):
            raise ValueError("Joint accuracy mismatch")
    sweep = reports["sweep"]["decisions"]
    for row in tables["sweep"]:
        pred = sweep[row["method"]]
        if any(int(row[k]) != recount(v) for k, v in pred.items()):
            raise ValueError("Subtraction sweep mismatch")
        pairs = list(zip(LABELS, pred["probe_clean"], pred["probe_pgd"], sweep["first"]["probe_pgd"], strict=True))
        print(row["method"], "both", sum(y == a == b for y, a, b, _ in pairs),
              "new/lost vs first", sum(y == b and y != c for y, _, b, c in pairs),
              sum(y != b and y == c for y, _, b, c in pairs))
    return lines, {r["stage"]: r for r in tables["margins"]}, {
        (r["source"], r["method"]): r for r in tables["bias"]}


def plot(lines, margins, images):
    chinese, font = fonts()
    if not chinese:
        raise RuntimeError("Install Microsoft YaHei, SimHei or Noto Sans CJK for the Chinese figure")
    navy, secondary, grid = "#132e43", "#486273", "#e7edf0"
    teal, blue, amber = "#087968", "#416baa", "#b95124"
    page = Image.new("RGB", (1560, 990), "#f1f5f6")
    draw = ImageDraw.Draw(page)

    def label(x, y, text, size=22, color=navy, anchor="lm"):
        draw.text((x, y), str(text), font=font(size), fill=color, anchor=anchor)

    def bar(x, y, width, n, color, limit=200):
        draw.rectangle((x, y-6, x+width, y+6), fill=grid)
        endpoint = x+round(width*n/limit)
        if n:
            draw.rectangle((x, y-6, endpoint, y+6), fill=color)
        label(x+width+60, y, n, 21, color, "rm")

    label(44, 49, "首步让类别更容易读出，但图像仍有明显失真", 41)
    label(46, 103, "线性幅度 MSTAR   /   10 类各 20 张   /   已有 PGD-20，8/255   /   同一共享扩散模型   /   探索性对照", 23, secondary)
    for x in (36, 790):
        for top, bottom in ((144, 570), (590, 928)):
            draw.rounded_rectangle((x, top, x+734, bottom), radius=16, fill="white")

    label(62, 185, "1    各自用干净训练图拟合线性头", 29)
    label(62, 227, "ResNet-18 第四层，正确张数", 21, secondary)
    label(483, 227, "干净", 21, blue)
    label(565, 227, "受扰", 21, teal)
    stages = [("raw", "原始输入"), ("noise100", "只加噪 100"), ("weak", "100/180 弱扣除"),
              ("first", "100/180 强扣除"), ("ddim01", "180/180 首步"),
              ("ddim10", "DDIM 第 10 步"), ("ddim20", "DDIM 末图")]
    for i, (tag, title) in enumerate(stages):
        y = 272+44*i
        label(62, y, title, 21)
        for dy, key, color in ((-10, "clean", blue), (10, "pgd", teal)):
            bar(250, y+dy, 412, int(lines[tag][key]), color)

    label(816, 185, "2    扰动改变了多少次正确判别", 29)
    n = int(margins["raw"]["n"])
    label(816, 227, f"七路干净图都判对的同一批 {n} 张，越界越少越好", 21, secondary)
    for i, (tag, title) in enumerate(stages):
        y = 272+44*i
        label(816, y, title, 21)
        bar(1005, y, 412, int(margins[tag]["crossed"]), amber, n)

    label(62, 632, "3    把首步配对差加回已知干净原片", 29)
    label(62, 675, "各模型读自身来源，正确张数", 21, secondary)
    label(483, 675, "加回", 21, teal)
    label(565, 675, "反向", 21, amber)
    for i, (key, name) in enumerate(zip(READERS, ("ResNet-18", "VGG-19", "ViT-Tiny"), strict=True)):
        y = 731+56*i
        label(62, y, name)
        for dy, tag, color in ((-11, "oracle", teal), (11, "oracle_negated", amber)):
            bar(250, y+dy, 412, int(images[key, tag][key]), color)
    label(62, 895, "两种操作均需原片，只能用于诊断方向的作用。", 21, amber)

    label(816, 632, "4    用实际能得到的图估计偏差", 29)
    label(816, 675, "ResNet-18 自身来源", 21, secondary)
    for x, title in ((1160, "判对"), (1290, "RMSE"), (1485, "严格恢复")):
        label(x, 675, title, 21, secondary, "rm")
    for i, (key, name) in enumerate([("input", "受扰图"), ("via_local", "局部图估计偏差"),
                                     ("ddim", "直接读 DDIM 末图"), ("via_ddim", "末图估计偏差")]):
        y = 720+42*i
        row = images[READERS[0], key]
        label(816, y, name)
        label(1160, y, row[READERS[0]], 22, teal, "rm")
        label(1290, y, f"{float(row['rmse']):.2f}", 22, navy, "rm")
        label(1485, y, row["strict_recovery"], 22, amber, "rm")
    label(816, 895, "RMSE 按 0 至 255 灰度计算。每行 200 张。", 21, secondary)
    label(42, 960, "严格恢复要求原片判对、受扰后判错、输出重新判对，并且同一张图的 RMSE、SSIM、亮区交并比和边缘余弦全部改善。", 21, secondary)
    page.save(DOC/"figures/first_geometry.png", optimize=True)


if __name__ == "__main__":
    plot(*verified())
