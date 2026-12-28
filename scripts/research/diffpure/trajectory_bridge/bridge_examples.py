"""Draw median-within-outcome image comparisons from locally checked float tensors."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import pair_tables as pt
import experiment as ex

FIG = pt.DOC.parent/"figures"
NAVY = "#132E46"
BLUE = "#255D88"
GREEN = "#006956"
RED = "#AE4025"
GREY = "#52677C"
OUT = pt.DOC/"tables"
CONFIG = pt.read(pt.DOC/"test_plan.json")["chosen"]
NAMES = pt.read(pt.DOC.parents[1]/"shared_restore/results/shared_test.json")["classes"]
RAW = ("test", "prior_180_single", "raw")
PREVIOUS = ("test", "prior_180_single", "fit")
MAIN = ("test", CONFIG["model"], CONFIG["method"])
NO_REVERSE = ("detail", "direct75_20", "input_q50")
DETAIL = ("detail", "direct75_20", "q50")
BASE = ("detail", "direct75_20", "plain")
CONDITIONS = (RAW, PREVIOUS, MAIN, BASE, DETAIL, NO_REVERSE)
FONT_DIR = Path("C:/Windows/Fonts")


def median_index(mask, rmse):
    eligible = np.flatnonzero(mask)
    if not len(eligible):
        raise ValueError("The specified outcome has no members")
    order = eligible[np.argsort(rmse[eligible], kind="stable")]
    return int(order[(len(order)-1)//2]), len(order)


def load(ids, route):
    collected, packets = {}, {}
    stamp = None
    for target in CONDITIONS:
        split, tag, method = target
        folder = pt.DOC/"measurements"/tag/split/route
        if folder not in packets:
            packets[folder] = pt.records(folder, ids)
            digest = pt.read(folder/"complete.json")["outputs"]["raw"]
            if stamp is None:
                stamp = digest
            if stamp != digest:
                raise ValueError("Input tensors differ")
        collected[target] = packets[folder][method]
    return collected


def pick(data, source):
    inp, low, prev = data[RAW], data[DETAIL], data[PREVIOUS]
    y = inp["label"]
    counts = pt.measures(low, inp)
    own = counts[source]
    error = low["rmse"]
    if source == "res":
        candidates = [("同图多模型纠正", counts["ext2_strict"] & own["strict"]),
                      ("语义参考错分", (low["ref"] != y) & ~own["hit"] & own["damaged"])]
    else:
        candidates = [("低档仍错分", own["damaged"] & ~own["hit"] & (prev[source] == y)),
                      ("低档严格纠正", own["strict"])]
    for name, mask in candidates:
        if np.any(mask):
            i, n = median_index(mask, error)
            yield name, i, n


def get_images(split, tag, route, indices):
    filename = ex.TEMP/"endpoints"/tag/split/(route+".pt")
    history = pt.read(pt.DOC/"measurements"/tag/split/route/"complete.json")
    cache = pt.read(filename.with_suffix(".json"))
    if (cache["identity"] != [history["config"]] or cache["sha256"] != history["cache"]
            or ex.s.sha(filename) != history["cache"]):
        raise ValueError(f"{tag} does not match the recorded image tensors")
    source = torch.load(filename, map_location="cpu", weights_only=True, mmap=True)
    return {m: source[m][indices, 0].numpy() for s, t, m in CONDITIONS if (s, t) == (split, tag)}


def collect():
    ids = pt.read(pt.DOC/"splits/test.json")["samples"]
    if ids != pt.read(pt.DOC/"splits/detail.json")["samples"]:
        raise ValueError("Test order differs")
    rows, records = [], []
    for route, source in (("res8_pgd", "res"), ("mob8_pgd", "mob")):
        data = load(ids, route)
        selected = list(pick(data, source))
        indices = [i for _, i, _ in selected]
        images = {k: {} for k in indices}
        clean = get_images("test", "prior_180_single", "clean", indices)["raw"]
        for split, tag in dict.fromkeys(k[:2] for k in CONDITIONS):
            values = get_images(split, tag, route, indices)
            for m, arr in values.items():
                for j, i in enumerate(indices):
                    images[i][split, tag, m] = arr[j]
        for j, (name, i, n) in enumerate(selected):
            info = dict(case=len(rows)+1, selection=name, subset=n, sample=ids[i], index=i,
                        truth=NAMES[int(data[RAW]["label"][i])], reader=source, route=route)
            orig = clean[j]
            gallery = []
            for entry in CONDITIONS:
                split, tag, kind = entry
                d, a = data[entry], images[i][entry]
                rms = float(np.sqrt(np.mean((a.astype(float)-orig)**2))*255)
                if abs(rms-d["rmse"][i]) > 5e-5:
                    raise ValueError("Reconstructed panel mismatch")
                quality = pt.measures(d, data[RAW])
                record = dict(**info, split=split, model=tag, method=kind, source_pred=NAMES[int(d[source][i])],
                              ref=NAMES[int(d["ref"][i])], external_strict=int(quality["ext2_strict"][i]),
                              strict=int(quality[source]["strict"][i]),
                              **{k: d[k][i] for k in pt.KEYS}, sha256=hashlib.sha256(a.tobytes()).hexdigest())
                gallery.append((a, record))
                records.append(record)
            rows.append((info, orig, gallery))
    pt.write(OUT/"examples.csv", records)
    return rows


def render(rows):
    if not rows:
        raise ValueError("No matching outcomes for the illustration")
    font_file = os.environ.get("ADVPUR_CN_FONT", str(FONT_DIR/"msyh.ttc"))
    bold_file = os.environ.get("ADVPUR_CN_BOLD", str(FONT_DIR/"msyhbd.ttc"))
    width, tile, stride, left, height = 2010, 232, 247, 257, 504
    page = Image.new("RGB", (width, 226+height*len(rows)+117), "#FFFFFF")
    pen = ImageDraw.Draw(page)

    def label(x, y, value, size=23, color=NAVY, bold=False, anchor="lm"):
        f = ImageFont.truetype(bold_file if bold else font_file, size)
        pen.text((x, y), value, fill=color, font=f, anchor=anchor)

    def paste(pixels, x, y):
        a = np.rint(255*np.clip(pixels, 0, 1)).astype(np.uint8)
        picture = Image.fromarray(a).resize((tile, tile), Image.Resampling.NEAREST)
        page.paste(picture.convert("RGB"), (x, y))

    label(32, 54, "同一张 SAR 原片，识别与保真能否同时改善？", 44, bold=True)
    label(34, 114, "MSTAR SOC  ·  固定 PGD-20 输入  ·  每组取 20 档直接配对校正后整图 RMSE 排序的中位样本  ·  读图模型与扰动来源一致", 24, GREY)
    headers = ("原片", "受扰输入", "180 档原方案", "40 档纠偏桥", "20 档无引导", "20 档直接配对", "直接校正输入")
    for j, title in enumerate(headers):
        label(left+stride*j+tile//2, 181, title, 26, BLUE if j in (3, 5) else NAVY, True, "mm")
    for i, (info, original, gallery) in enumerate(rows):
        y = 214+height*i
        pen.line((30, y-2, width-30, y-2), fill="#D5DFE6", width=2)
        reader = "ResNet-18" if info["reader"] == "res" else "MobileNet-v1"
        label(32, y+43, f"{i+1:02d}   {reader}", 23, BLUE, True)
        label(32, y+96, info["selection"], 25, bold=True)
        label(32, y+143, "真类  "+info["truth"], 23)
        label(32, y+193, f"组内 {info['subset']} 张", 22, GREY)
        label(32, y+260, "预测  /  RMSE", 22, GREY)
        label(32, y+337, "与原片绝对差", 22, GREY)
        label(32, y+379, "0 至 24 灰度", 21, GREY)
        paste(original, left, y+14)
        label(left+tile//2, y+264, "干净原片", 21, GREY, anchor="mm")
        label(left+tile//2, y+335, "20 档参考", 21, GREY, anchor="mm")
        r = gallery[4][1]["ref"]
        label(left+tile//2, y+379, r, 26, GREEN if r == info["truth"] else RED, True, "mm")
        label(left+tile//2, y+431, f"样本 #{info['index']}", 20, GREY, anchor="mm")
        for j, (a, record) in enumerate(gallery, start=1):
            x = left+j*stride
            paste(a, x, y+14)
            color = GREEN if record["source_pred"] == info["truth"] else RED
            label(x+tile//2, y+264, f"{record['source_pred']}  /  {record['rmse']:.2f}", 22, color, True, "mm")
            # Full 128x128 field shown twice, once in linear gray, once as absolute error.
            error = np.abs(a-original)*(255/24)
            mini = Image.fromarray(np.rint(255*np.minimum(error, 1.)).astype(np.uint8))
            mini = mini.resize((190, 190), Image.Resampling.NEAREST)
            page.paste(mini.convert("RGB"), (x+(tile-190)//2, y+292))
    edge = 220+height*len(rows)
    label(33, edge+24, "每组上行为同一显示范围的幅度图，下行为绝对差图，越亮表示误差越大。分类和误差均从原始浮点图计算。绿色为判对，红色为判错。", 22, GREY)
    label(33, edge+72, "最后两列共用同一首步参考和十次中位数容差校正，容差各自由干净分支校准。样本编号从 0 开始。示例按结果分组，不能代表总体比例。", 22, GREY)
    FIG.mkdir(exist_ok=True, parents=True)
    page.save(FIG/"examples.png", optimize=True)


if __name__ == "__main__":
    render(collect())
