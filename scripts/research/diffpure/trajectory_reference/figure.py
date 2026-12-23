"""Plot recorded error components using the local Chinese font, without model inference."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/trajectory_reference"
with (DOC/"results/drift.csv").open(encoding="utf-8") as f:
    data = {row["source"]: row for row in csv.DictReader(f)}

canvas = Image.new("RGB", (1480, 620), "white")
draw = ImageDraw.Draw(canvas)


def label(x, y, text, size=22, color="#18344d", anchor="lm"):
    draw.text((x, y), text, fill=color, font=ImageFont.truetype("msyh.ttc", size), anchor=anchor)


label(48, 52, "同一条扩散轨迹上的两种误差", 34)
for i, (key, title, color) in enumerate([("clean_error", "干净图上的误差", "#2775a3"),
                                         ("paired_drift", "扰动引起的偏移", "#cc672e")]):
    x = 935 + i*255
    draw.rectangle((x, 40, x+24, 64), color)
    label(x+35, 52, title, 23)
    for left, prefix, header, limit in [(50, "fc", "直接读取深层", 3.2),
                                       (785, "123", "前三层联合估计干净深层", .20)]:
        if i == 0:
            label(left, 127, header, 27)
            for k in range(5):
                y = 490-75*k
                draw.line((left+70, y, left+640, y), fill="#dce4ea", width=2)
                label(left+56, y, f"{limit*k/4:.2f}", 19, "#557087", "rm")
        for j, (step, desc) in enumerate([("first", "首步估计"), ("mid", "第 10 步估计"), ("end", "终点")]):
            value = float(data[prefix+"_"+step][key])
            center = left+165+190*j
            xbar = center+(-40 if i == 0 else 40)
            y = round(490-300*value/limit)
            draw.rectangle((xbar-33, y, xbar+33, 490), fill=color)
            label(xbar, y-18, f"{value:.3f}", 21, color, "mm")
            if i == 0:
                label(center, 520, desc, anchor="mm")
label(48, 580, "MSTAR SOC  ·  413 对验证图  ·  固定 PGD-10  ·  纵轴为深层特征逐维均方差，两图量程不同。总误差还含交叉项。", 22, "#557087")
canvas.save(DOC/"drift.png")
