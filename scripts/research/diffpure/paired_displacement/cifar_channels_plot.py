"""Chinese summary charts drawn entirely from the archived, per-condition CSV files."""

import csv
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from cifar_channels_report import DOC, MAIN

NAMES = ("平均后补方差", "局部自适应融合", "中段纹理与末段统计")
FONT = Path(os.environ.get("CIFAR_FONT", "C:/Windows/Fonts/msyh.ttc"))
BOLD = Path(os.environ.get("CIFAR_BOLD", "C:/Windows/Fonts/msyhbd.ttc"))
NAVY = "#16334A"
BODY = "#335067"
MUTED = "#50677B"
LINE = "#DCE5EC"
TEAL = "#007365"
BLUE = "#245DA8"
RUST = "#B24925"
PAPER = "#F2F6F8"
WHITE = "#FFFFFF"


def caption(d, x, y, s, size=22, color=BODY, bold=False, anchor="lm"):
    d.text(
        (x, y), s, font=ImageFont.truetype(str(BOLD if bold else FONT), size), fill=color, anchor=anchor
    )


def read_table(table, **conditions):
    with (DOC / (table + ".csv")).open(encoding="utf-8-sig") as file:
        return [
            r
            for r in csv.DictReader(file)
            if r["case"] == "colour" and all(r[k] == v for k, v in conditions.items())
        ]


def row(source, **conditions):
    (single,) = [r for r in source if all(r[k] == v for k, v in conditions.items())]
    return single


def sheet(height, head, description):
    image = Image.new("RGB", (1680, height), PAPER)
    d = ImageDraw.Draw(image)
    caption(d, 60, 54, head, 36, NAVY, True)
    caption(d, 60, 109, description, 22, MUTED)
    return image, d


def stages():
    im, d = sheet(
        1194,
        "同一批图上，分类恢复与图像保真各改善了多少",
        "CIFAR-10  ·  200 张原片  ·  固定 PGD-100 CE 与 margin 各 200 张  ·  ResNet-18  ·  主场 501010",
    )
    scores = read_table("overall", reader="resnet18", group="fixed")
    aux = read_table("overall", reader="resnet18", group="clean")
    x0 = (464, 875, 1268)
    width = 205
    for col, name in enumerate(("准确率   ↑", "RMSE   ↓", "联合成功   ↑")):
        caption(d, x0[col] + 115, 169, name, 23, NAVY, True, "mm")
    caption(d, 77, 169, "重建方法", 23, NAVY, True)
    caption(d, 309, 169, "误改", 23, NAVY, True, "mm")
    for j, key in enumerate(MAIN):
        y0 = 205 + 285 * j
        d.rounded_rectangle((53, y0, 1627, y0 + 266), radius=15, fill=WHITE)
        caption(d, 78, y0 + 30, NAMES[j], 23, NAVY, True)
        for i, (tag, label) in enumerate(
            (
                ("", "原版"),
                ("_new", "① 响应校正"),
                ("_fix", "② 局部保真"),
                ("_split", "③ 分通道校正"),
                ("_plain", "② 与参考图平均"),
            )
        ):
            y = y0 + 72 + i * 42
            v = row(scores, method=key + tag)
            clean = row(aux, method=key + tag)
            style = [MUTED, BLUE, BLUE, TEAL, RUST][i]
            caption(d, 80, y, label, 20, style, i == 3)
            caption(d, 309, y, clean["spoilt"] + " / 182", 20, BODY, False, "mm")
            for x, value, scale, fmt in zip(
                x0, ("acc", "rmse", "joint"), (100, 8, 364), (".2f", ".3f", ".0f"), strict=True
            ):
                val = float(v[value])
                label = format(val, fmt) + dict(acc="%", rmse="", joint=" / 364")[value]
                d.rounded_rectangle((x, y - 6, x + width, y + 6), 6, fill=LINE)
                d.rounded_rectangle((x, y - 6, x + round(width * val / scale), y + 6), 6, fill=style)
                caption(d, x + width + 20, y, label, 20, style, i == 3)
    caption(
        d,
        60,
        1092,
        "联合成功要求原片判对、受扰判错，处理后既判回正确类别，又比受扰输入更接近原片。",
        22,
        NAVY,
        True,
    )
    caption(
        d,
        60,
        1140,
        "误改按原本正确的干净图计数。RMSE 用 0–255 单位。每列从 0 开始，满格依次为 100%、8、364 次。",
        21,
        MUTED,
    )
    im.save(DOC / "stages.png")


def layers():
    im, d = sheet(
        1008,
        "补充纹理后，深层相似度为什么提高",
        "第一轮补纹理前后  ·  固定受扰输入 400 次判读  ·  比较与同一张原片的 ResNet-18 末层池化向量余弦",
    )
    data = read_table("contributions", metric="deep", group="fixed")
    gates = read_table("parity", metric="deep", group="fixed", ref="center")
    for i, k in enumerate(MAIN):
        caption(d, 653 + 360 * i, 173, NAMES[i], 21, NAVY, True, "mm")
    for j, (heading, labels) in enumerate(
        (
            (
                "A    替换 layer1 的特征成分，按六种次序平均贡献",
                [
                    ("mean", "通道均值"),
                    ("spread", "通道标准差"),
                    ("pattern", "标准化空间形状"),
                    ("total", "实际总变化"),
                ],
            ),
            (
                "B    同一张图加减相同纹理，替换不同位置的响应",
                [
                    ("both", "正负号真实输入的平均变化"),
                    ("rect_even", "只留首个 ReLU 的共同变化"),
                    ("block_even", "只留 layer1 的共同变化"),
                    ("block_positive_odd", "只留 layer1 的符号差异并截断"),
                ],
            ),
        )
    ):
        top = 211 + j * 346
        d.rounded_rectangle((53, top, 1627, top + 326), 15, fill=WHITE)
        caption(d, 78, top + 35, heading, 22, NAVY, True)
        for i, key in enumerate(MAIN):
            zero = 550 + 360 * i
            for tick in (0, 10, 20):
                px = zero + tick * 8
                d.line((px, top + 92, px, top + 301), fill=MUTED if tick == 0 else LINE, width=2)
                caption(d, px, top + 76, str(tick), 16, MUTED, False, "mm")
            for index, (item, label) in enumerate(labels):
                y = top + 122 + index * 52
                if i == 0:
                    caption(d, 78, y, label, 20, BODY)
                if j == 0:
                    v = row(data, method=key, effect=item)
                    mu = float(v["delta"]) * 1e3
                else:
                    v = row(gates, method=key, stage=item)
                    mu = float(v["mean"]) * 1e3
                lo, hi = [float(v[k]) * 1.0e3 for k in ("lo", "hi")]
                color = (
                    RUST if mu < 0 else TEAL if (j == 0 and index == 0 or j == 1 and index == 2) else BLUE
                )
                d.line((zero + lo * 8, y, zero + hi * 8, y), fill=color, width=3)
                for end in (lo, hi):
                    d.line((zero + end * 8, y - 6, zero + end * 8, y + 6), fill=color, width=2)
                mid = zero + mu * 8
                d.ellipse((mid - 6, y - 6, mid + 6, y + 6), fill=color)
                caption(d, zero + 297, y, f"{mu:+.2f}", 19, color, True, "rm")
    caption(
        d,
        60,
        934,
        "点与线为余弦变化及按原片配对的 95% 区间，均放大 1000 倍。A 以未补纹理的图为基准，B 以正负图像的中点为基准。",
        20,
        MUTED,
    )
    caption(
        d,
        60,
        973,
        "两组干预只用于解释网络响应。相似度提高不能单独证明准确率提高或恢复了真实纹理。",
        20,
        MUTED,
    )
    im.save(DOC / "layers.png")


if __name__ == "__main__":
    stages()
    layers()
