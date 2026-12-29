"""Reproduce summary graphics from verified metrics and preselected thumbnails. No model inference."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.spatial import audit, protocol as proto

NAMES = {"resnet18": "ResNet-18", "vgg19": "VGG-19", "vit_tiny_patch16": "ViT-Tiny"}
DEST = proto.DOC/"figures"
INK, MUTED, RULE, BG = "#102d41", "#465e71", "#cfdee4", "#f3f7f8"
BLUE, GREEN, ORANGE = "#235fa4", "#00755e", "#bb4727"


@lru_cache(maxsize=None)
def face(size, bold=False):
    for fname in (("msyhbd.ttc" if bold else "msyh.ttc"), "NotoSansCJK-Regular.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(fname, size)
        except OSError:
            pass
    raise RuntimeError("Rendering needs a CJK font, e.g. Noto Sans CJK")


def label(d, xy, content, size=22, color=INK, align="lm", bold=False):
    d.text(xy, str(content), font=face(size, bold), fill=color, anchor=align)


def data(name):
    with (proto.RESULTS/name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def overview():
    errors = {r["source"]: r for r in data("errors_test.csv") if r["method"] == "joint" and r["subset"] == "recovered"}
    steps = [r for r in data("energy_test.csv") if r["method"] == "joint"]
    base = {r["source"]: r for r in data("test.csv") if r["method"] == "joint"}
    img = Image.new("RGB", (1620, 1000), BG)
    d = ImageDraw.Draw(img)
    label(d, (46, 51), "分类判回后，图像离干净原片有多远？", 39, bold=True)
    label(d, (48, 108), "线性 MSTAR   /   局部条件与方向约束联合训练   /   三组固定 PGD-20，每组 200 张，沿用同一批原片", 23, MUTED)
    label(d, (48, 178), "01    按同一张图逐项核对", 29, bold=True)
    label(d, (478, 181), "判回要求干净时正确、受扰后出错、净化后正确。下两行均取判回样本的子集。", 21, MUTED)
    label(d, (48, 550), "02    沿 20 步反向轨迹分解误差", 29, bold=True)
    for x, text, color in ((774, "垂直于扰动的分量", ORANGE), (1137, "平行于扰动的分量", BLUE)):
        d.line((x, 552, x+45, 552), fill=color, width=5)
        label(d, (x+58, 551), text, 22, color, bold=True)
    for j, (key, name) in enumerate(NAMES.items()):
        left = 45+516*j
        row, raw = errors[key], base[key]
        if row["n"] != raw["recovered"] or row["strict"] != raw["strict"]:
            raise ValueError("Wrong recovery denominator")
        for top, bottom in ((226, 480), (610, 902)):
            d.rounded_rectangle((left, top, left+496, bottom), radius=14, fill="white", outline=RULE)
        label(d, (left+22, 263), name, 26, bold=True)
        label(d, (left+473, 266), f"可判回 {raw['eligible']} 张", 20, MUTED, "rm")
        for i, (field, text, color) in enumerate((("n", "判回", BLUE), ("rmse_better", "灰度更近", GREEN),
                                                   ("strict", "四项都改善", GREEN))):
            y = 321+54*i
            val = int(row[field])
            x = left+164
            label(d, (left+22, y), text, 21)
            d.rectangle((x, y-10, x+240, y+10), fill="#e8eff2")
            if val:
                d.rectangle((x, y-10, x+round(240*val/200), y+10), fill=color)
            label(d, (left+468, y), val, 23, color, "rm", True)
        series = [r for r in steps if r["source"] == key]
        label(d, (left+22, 641), name+"   /   灰度均方误差", 21, bold=True)
        def screen(step, value):
            return (left+61+349*(step-1)/19, 837-2.27*value)
        for val in (0, 20, 40, 60):
            x, y = screen(1, val)
            label(d, (x-10, y), val, 18, MUTED, "rm")
            d.line((x, y, x+350, y), fill=RULE, width=1)
        for record in series:
            s = int(record["step"])
            label(d, (screen(s, 0)[0], 867), s, 18, MUTED, "mm")
        for field, color in (("perpendicular_mse", ORANGE), ("parallel_mse", BLUE)):
            pts = [screen(int(r["step"]), float(r[field])) for r in series]
            d.line(pts, fill=color, width=4, joint="curve")
            for x, y in pts:
                d.ellipse((x-5, y-5, x+5, y+5), fill=color)
            label(d, (pts[-1][0]+12, pts[-1][1]), f"{float(series[-1][field]):.1f}", 21, color, bold=True)
    label(d, (47, 941), "下图横轴为反向预测次数，纵轴为每组全部 200 张的均方误差。两分量相加等于该步总均方误差。", 21, MUTED)
    label(d, (47, 974), "四项指标为灰度 RMSE、SSIM、最亮 1% 区域交并比和边缘余弦。这里评估固定输入，未针对完整净化链重做攻击。", 20, MUTED)
    img.save(DEST/"diagnosis.png", optimize=True)

def examples(groups, classes):
    # Use all ten preselected chips, in the same order as the evaluation cache.
    keys = ("input", "local", "joint")
    sample = groups["input"]["sample"]
    if any(groups[k]["sample"] != sample for k in keys) or sorted(i%10 for i in sample) != list(range(10)):
        raise ValueError("Expected one stable index from each class across methods")
    items = []
    for source, title in NAMES.items():
        for index, pos in enumerate(sample):
            truth = pos%10
            views = [("input", "clean"), *((k, source) for k in keys)]
            images, notes = [], []
            for name, route in views:
                scores = groups[name]["metrics"][route]
                prediction = int(scores[source][pos])
                rmse = float(scores["rmse"][pos])
                ssim = float(scores["ssim"][pos])
                items.append(dict(source=source, index=pos, category=classes[truth], route=route, method=name,
                                  prediction=classes[prediction], correct=int(prediction == truth), rmse=rmse,
                                  ssim=ssim, bright_iou=float(scores["bright_iou"][pos]),
                                  edge_cos=float(scores["edge_cos"][pos])))
                images.append(groups[name]["images"][route][index, 0].numpy())
                notes.append((classes[prediction], prediction == truth, rmse, ssim))
            yield source, title, index, pos, classes[truth], images, notes
    proto.save_csv(proto.RESULTS/"examples.csv", items)


def mosaic(rows, filename, title):
    tile, gap = 180, 18
    w, h = 1590, 287*len(rows)+269
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    label(d, (40, 47), title, 34, bold=True)
    label(d, (41, 100), "图下为来源分类器预测和 RMSE。绿色表示判对，红色表示判错。右侧为相对原片的绝对误差，亮度统一放大 10 倍。", 21, MUTED)
    for i, head in enumerate(("干净原片", "受扰输入", "局部条件", "联合方案", "输入误差", "局部误差", "联合误差")):
        mid = 183+i*(tile+gap)+tile//2
        label(d, (mid, 163), head, 22, INK if i < 4 else MUTED, "mm", True)
    for j, (_, reader, _, pos, name, images, notes) in enumerate(rows):
        y = 199+j*287
        d.line((39, y-10, w-40, y-10), fill=RULE, width=2)
        label(d, (40, y+48), reader, 20, INK, bold=True)
        label(d, (40, y+95), name, 22, INK, bold=True)
        label(d, (40, y+133), f"编号 {pos}", 19, MUTED)
        errors = [(np.abs(a.astype(np.int16)-images[0])*10).clip(0, 255).astype(np.uint8) for a in images[1:]]
        for i, arr in enumerate([*images, *errors]):
            x = 183+i*(tile+gap)
            pic = Image.fromarray(arr).resize((tile, tile), Image.Resampling.NEAREST)
            img.paste(pic, (x, y+6))
            mid = x+tile//2
            if i < 4:
                pred, success, rmse, _ = notes[i]
                label(d, (mid, y+214), pred, 22, GREEN if success else ORANGE, "mm", True)
                label(d, (mid, y+246), f"RMSE  {rmse:.2f}", 19, MUTED, "mm")
            else:
                label(d, (mid, y+224), f"SSIM  {notes[i-3][3]:.3f}", 19, MUTED, "mm")
    label(d, (40, h-36), "每类按样本标识预选一张。缩略图与误差图使用 8 位灰度，所有分类和数值均基于量化前的图像。编号从 0 开始。", 20, MUTED)
    img.save(DEST/filename, optimize=True)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    base, groups = audit.read_cache("test", resources.configuration())
    extra = resources.read_json(proto.RESULTS/"errors_test.json")
    if (extra["parents"]["main"] != base["tables"]
            or any(file_hash(proto.RESULTS/p) != h for p, h in extra["tables"].items())):
        raise ValueError("Different baseline or changed error scores")
    info = resources.read_json(proto.DOC.parent/"results"/"classifiers.json")
    rows = list(examples(groups, info["splits"]["train"]["classes"]))
    first = [r for r in rows if r[2] == 0]
    overview()
    mosaic(first, "examples.png", "同一张 "+first[0][4]+" 原片，在三种固定攻击下的净化结果")
    for source, title in NAMES.items():
        mosaic([r for r in rows if r[0] == source], source+".png", title+" 来源   /   十类预选实例与误差图")
    figures = {k+".png": file_hash(DEST/(k+".png")) for k in ("examples", "diagnosis", *NAMES)}
    atomic_json(proto.RESULTS/"examples.json", dict(scope="fixed_hash_selection", indices=groups["input"]["sample"],
                code=file_hash(__file__), table=file_hash(proto.RESULTS/"examples.csv"),
                baseline=base["tables"], diagnostics=extra["tables"], figures=figures))
    print("Rendered", len(figures), "figures for", len(rows), "chip/source pairs")


if __name__ == "__main__":
    main()
