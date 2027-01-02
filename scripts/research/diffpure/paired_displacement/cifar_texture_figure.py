"""Plot the locked holdout and its offline controls using only the CSV archive."""

import csv, os
from PIL import Image, ImageDraw, ImageFont
from cifar_texture_report import ROOT


def draw():
    with (ROOT / "overall.csv").open(encoding="utf-8") as f:
        rows = {
            r["method"]: r for r in csv.DictReader(f) if r["case"] == "hold" and r["route"] == "fixed"
        }
    sheet = Image.new("RGB", (1440, 900), "#f1f5f8")
    d = ImageDraw.Draw(sheet)
    ink, muted, teal, orange = "#163046", "#456175", "#007a73", "#bb4e1b"

    def label(x, y, msg, size=20, color=ink, bold=False, anchor="lm"):
        font = os.environ.get(
            "CHINESE_FONT", "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"
        )
        d.text((x, y), msg, font=ImageFont.truetype(font, size), fill=color, anchor=anchor)

    label(44, 55, "越晚提取纹理，像素误差越小，受扰响应沿原扰动方向的分量越大", 37, ink, True)
    label(
        46,
        111,
        "CIFAR-10   /   200 张独立复核图 × 2 组固定 PGD-100   /   ResNet-18   /   固定末步 5×5 局部统计",
        22,
        muted,
    )
    steps = [1, 5, 10, 15, 20]
    charts = [
        ("受扰准确率 (%)", "acc", 60, 82, teal, 2),
        ("像素 RMSE (0–255)", "rmse", 6, 9, teal, 2),
        ("沿原扰动的投影系数", "projection", 0, 0.30, orange, 3),
        ("真实类别间隔损失", "margin_drop", 0, 20, orange, 2),
    ]
    for j, (title, key, lo, hi, color, digits) in enumerate(charts):
        x = 44 + 346 * j
        d.rounded_rectangle((x, 155, x + 317, 477), 18, "white")
        label(x + 20, 191, title, 22, ink, True)
        for t in (234, 322, 410):
            d.line((x + 25, t, x + 290, t), "#d9e3eb", 2)
        pts = []
        for i, k in enumerate(steps):
            val = float(rows[f"t{k}"][key])
            xx = x + 37 + 60 * i
            yy = 410 - 176 * (val - lo) / (hi - lo)
            pts.append((xx, yy))
            label(
                xx,
                yy + (21 if key == "acc" and k == 20 else -21),
                f"{val:.{digits}f}",
                16,
                color,
                True,
                "mm",
            )
            label(xx, 442, str(k), 18, muted, False, "mm")
        d.line(pts, color, 4)
        for a, b in pts:
            d.ellipse((a - 5, b - 5, a + 5, b + 5), fill=color)
    label(720, 509, "横轴为第几次反向预测，四图纵轴分别缩放。", 19, muted, False, "mm")
    d.rounded_rectangle((44, 545, 1399, 859), 18, "white")
    label(72, 591, "离线方向替换   /   需要配对干净原图，不能作为实际净化成绩", 26, ink, True)
    for i, desc in enumerate(["受扰准确率", "原结果", "方向分量互换", "响应总量匹配", "替换量平移半图"]):
        label(193 + 265 * i, 661, desc, 22, muted, False, "mm")
    for j, (title, methods) in enumerate(
        [
            ("末步 → 降低投影", ("t20", "late_reduce", "late_scale", "late_shift")),
            ("首步 → 增大投影", ("t1", "early_add", "early_scale", "early_shift")),
        ]
    ):
        y = 732 + 70 * j
        label(193, y, title, 22, ink, True, "mm")
        for i, k in enumerate(methods):
            label(
                458 + 265 * i,
                y,
                f"{float(rows[k]['acc']):.2f}%",
                28,
                (teal if j == 0 else orange) if i == 1 else ink,
                True,
                "mm",
            )
    sheet.save(ROOT / "diagnosis.png")


if __name__ == "__main__":
    draw()
