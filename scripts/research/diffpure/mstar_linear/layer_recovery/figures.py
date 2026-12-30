"""Figures from verified observations. Uniform per-layer display scale, no per-chip stretching."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import sys

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from verify import DOC, ROOT, read, rows, verify

sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json
from advpur.research.diffpure.mstar_linear.cross_attack import protocol
from summarize import LOCAL

DEST = DOC/"figures"
INK, DIM, LINE = "#102f45", "#436076", "#d6e3e9"
GREEN, BLUE, RED = "#047561", "#2a5cab", "#b7482c"
SINGLE = {"noise100": "仅加噪 100", "first": "强扣除 100/180", "train_zero": "标定 100/180", "q140": "140/180"}
LABELS = {**SINGLE, **{f"{tag}{i:02}": f"{name}   第 {i} 步" for tag, name in
                        (("ddim", "标准 180"), ("direct", "direct75 120")) for i in (1, 5, 10, 15, 20)}}


@lru_cache(maxsize=32)
def font(size, bold):
    for path in ("msyhbd.ttc" if bold else "msyh.ttc", "NotoSansCJK-Regular.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError("A Chinese typeface is required")


def label(draw, x, y, value, size=22, color=INK, anchor="lm", bold=False):
    draw.text((int(x), int(y)), str(value), font=font(size, bold), anchor=anchor, fill=color)


def page(width, height, title, sub):
    img = Image.new("RGB", (width, height), "#f0f5f7")
    d = ImageDraw.Draw(img)
    label(d, 45, 54, title, 38, bold=True)
    label(d, 46, 110, sub, 21, DIM)
    return img, d


def save(img, name):
    img.save(DEST/(name+".png"), optimize=True)


def summary():
    data = {(r["stage"], int(r["layer"])): r for r in rows("features") if r["view"] == "map"}
    traj = {r["stage"]: r for r in rows("trajectory")}
    img, d = page(1770, 1305, "同域稳定与原始特征恢复，在哪一步出现？",
                  "ResNet-18  ·  200 张线性 MSTAR  ·  PGD-20  8/255  ·  同一随机场配对  ·  表格比较完整空间特征图")
    d.rounded_rectangle((33, 153, 1737, 1140), 20, fill="white", outline=LINE)
    groups = [("dx_da", "两路都处理后的相似度", BLUE, (41, 92, 153)),
              ("x_da", "与原始干净图的相似度", GREEN, (4, 110, 90)),
              ("delta", "相对处理前的相似度增量", INK, (4, 110, 90))]
    origin, width = 290, 105
    for j, (key, title, col, _) in enumerate(groups):
        left = origin + j*4*width
        label(d, left+210, 196, title, 23, col, "mm", True)
        d.line((left+9, 220, left+4*width-9, 220), fill=col, width=3)
        for i in range(4):
            label(d, left+width*(i+.5), 250, f"L{i+1}", 21, DIM, "mm", True)
    label(d, 61, 250, "处理条件", bold=True)
    label(d, 1640, 198, "原头", 21, INK, "mm", True)
    label(d, 1640, 248, "受扰准确率", 20, DIM, "mm")
    for j, stage in enumerate(["raw", *LABELS]):
        y = 303+53*j+sum(14 for k in (1, 5, 10) if j >= k)
        if j in (1, 5, 10):
            d.line((58, y-34, 1710, y-34), fill=LINE, width=2)
        label(d, 60, y, LABELS.get(stage, "未处理"), 21, bold=(stage in ("first", "train_zero", "direct20")))
        label(d, 1640, y, f"{int(traj[stage]['attacked'])/2:.1f}%", 22, INK, "mm", True)
        for g, (key, title, col, deep) in enumerate(groups):
            for i in range(4):
                x = origin+(g*4+i)*width
                r = data["first" if stage == "raw" else stage, i+1]
                v = float(r[key] if stage != "raw" else r["x_a"]) if stage != "raw" or g != 2 else 0.
                if v < 0:
                    deep_color, t = (185, 67, 36), min(1., -v*2)
                else:
                    deep_color, t = deep, min(1., v)
                fill = tuple(round((1-t)*245 + t*a) for a in deep_color)
                d.rounded_rectangle((x+3, y-22, x+width-3, y+22), 5, fill=fill)
                label(d, x+width/2, y, f"{v:+.3f}" if g == 2 else f"{v:.3f}",
                      20, "white" if t > .57 else INK, "mm", True)
    label(d, 47, 1184, "左组在各处理域内部中心化。中组统一采用原始干净训练均值。右组为中组减去首行，绿色表示接近，橙色表示偏离。", 21, DIM)
    label(d, 47, 1228, "每格先对同一原片求余弦再取平均。L1 至 L4 为四个残差阶段。轨迹取当步预测的干净图，未使用分类器校正。", 21, DIM)
    label(d, 47, 1271, "未处理行的左组与中组都比较原始干净图和受扰图。原头为冻结的 ResNet-18 原分类头。", 21, DIM)
    save(img, "overview")


def evidence():
    data = {(r["stage"], r["layer"]): r for r in rows("features") if r["view"] == "map"}
    tests = {(r["stage"], r["layer"], r["intervention"]): int(r["correct"])/2
             for r in rows("tail") if r["role"] == "a"}
    img, d = page(1660, 1145, "首步留下了哪些可以利用的信号？",
                  "上排比较 Layer1 完整特征图的中心化余弦。下排只在 Layer2 做一次替换，由剩下的冻结网络继续分类。")
    stages = ("noise100", "first", "q140", "train_zero")
    def bars(x, y, title, names, colors, categories, values, percent=False):
        d.rounded_rectangle((x, y, x+777, y+418), 18, fill="white", outline=LINE)
        label(d, x+25, y+36, title, 25, bold=True)
        for j, name in enumerate(names):
            left = x+25+j*244
            d.rectangle((left, y+72, left+17, y+87), fill=colors[j])
            label(d, left+26, y+80, name, 18, colors[j], bold=True)
        for j, (name, row) in enumerate(zip(categories, values, strict=True)):
            cy = y+140+j*74
            label(d, x+196, cy+10, name, 19, INK, "rm")
            for k, value in enumerate(row):
                ty = cy+21*(k-.5)
                start = x+212
                factor = value/100 if percent else value
                d.rounded_rectangle((start, ty-7, start+440, ty+7), 4, fill="#e7eff3")
                if factor > .01:
                    d.rounded_rectangle((start, ty-7, start+440*factor, ty+7), 4, fill=colors[k])
                label(d, x+746, ty, f"{value:.1f}%" if percent else f"{value:.3f}", 17, colors[k], "rm", True)
    names = [SINGLE[s] for s in stages]
    bars(36, 154, "01   相同噪声会抬高配对相似度", ["同图同噪声", "同图独立噪声", "同类异图同噪声"],
         [BLUE, GREEN, RED], names, [[float(data[s, "1"][k]) for k in ("dx_da", "dx_da2", "other_da")] for s in stages])
    bars(846, 154, "02   与未处理的干净原片比较", ["固定原始均值", "分别减去各域均值", "同类另一张原片"],
         [BLUE, GREEN, RED], names, [[float(data[s, "1"][k]) for k in ("x_da", "x_da_centered", "same_raw")] for s in stages])
    bars(36, 590, "03   恢复训练均值能让原网络读出更多类别", ["未改动", "通道平均偏移", "逐位置平均偏移"],
         [RED, BLUE, GREEN], names, [[tests[s, "2", k] for k in ("unchanged", "mean_shift", "matched_map")] for s in stages], True)
    bars(846, 590, "04   统一通道均值后，空间顺序仍然重要", ["保留空间起伏", "再打乱位置", "仅保留原通道均值"],
         [GREEN, RED, BLUE], names, [[tests[s, "2", k] for k in ("fixed_mean", "fixed_shuffle", "mean_only")] for s in stages], True)
    label(d, 45, 1057, "每个条件都用同样的 200 个编号。均值只取自 500 张干净训练图。打乱时所有通道共享同一套位置置换。", 21, DIM)
    label(d, 45, 1101, "逐位置修正依赖训练图布局。下排改变的是中间激活，不能当作输出图像的准确率或成像恢复。", 21, DIM)
    save(img, "evidence")


def examples():
    meta = read("protocol")["identity"]
    def load(tag):
        return protocol.cached(LOCAL/(tag+".pt"), meta)["examples"]
    groups = {**load("raw"), **{t: load(t) for t in ("first", "train_zero", "q140", "ddim20", "direct20")}}
    prediction = read("predictions")["original"]
    names = ["原始干净", "受扰输入", "强扣除", "标定扣除", "140/180", "标准末图", "direct75 末图"]
    # Same display range across all original IDs and methods in each layer.
    maxval = {k: max(float(v[k].max()) for v in groups.values()) for k in (1, 2)}
    palette = np.array([[10, 27, 59], [13, 102, 121], [26, 175, 157], [230, 224, 119], [255, 246, 214]])
    img, d = page(1590, 2100, "同一张 SAR 图在原网络中的空间响应",
                  "按原抽样顺序展示前三张，列标题下方是原分类头判别。亮度图使用统一灰度范围。所有空间图保留原始格点。")
    for j, title in enumerate(names):
        label(d, 274+193*j, 170, title, 22, INK, "mm", True)
    for i in range(3):
        top = 207+600*i
        d.rounded_rectangle((27, top, 1563, top+583), 14, fill="white", outline=LINE)
        label(d, 50, top+34, meta["classes"][i], 24, INK, bold=True)
        for line, title in enumerate(("输入图", "Layer1", "Layer2")):
            label(d, 49, top+135+175*line, title, 20, INK, bold=True)
        for j, (tag, group) in enumerate(groups.items()):
            cx = 274+193*j
            pred = prediction["raw"][tag] if tag in ("x", "a") else prediction[tag]["a"]
            p = int(pred[i])
            label(d, cx, top+31, meta["classes"][p], 20, GREEN if p == i else RED, "mm", True)
            for line, key in enumerate(("image", 1, 2)):
                data = group[key][i].squeeze().numpy()
                if key == "image":
                    view = Image.fromarray(np.rint(data*255).astype("uint8")).convert("RGB")
                else:
                    level = np.sqrt(data/maxval[key])
                    rgb = np.stack([np.interp(level, np.linspace(0, 1, len(palette)), v) for v in palette.T], -1)
                    view = Image.fromarray(rgb.round().astype("uint8"))
                img.paste(view.resize((168, 168), Image.Resampling.NEAREST), (cx-84, top+52+175*line))
    label(d, 43, 2033, "空间图为各通道减自身空间均值后的均方根。每层使用全图统一色阶，深蓝到浅黄表示由弱到强。", 21, DIM)
    label(d, 43, 2074, "这些图用于观察响应位置，不表示类别贡献或物理散射点真值。绿色判对，橙色判错。", 21, DIM)
    save(img, "examples")
    return maxval


if __name__ == "__main__":
    verify(artwork=False)
    DEST.mkdir(exist_ok=True, parents=True)
    summary()
    evidence()
    scale = examples()
    meta = read("protocol")["identity"]
    atomic_json(DOC/"results/figures.json", dict(sample=meta["test_hash"], examples=meta["test_ids"][:3],
                rms_max=scale, display="sqrt(RMS / per-layer maximum)",
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DEST.glob("*.png"))}))
    verify()
