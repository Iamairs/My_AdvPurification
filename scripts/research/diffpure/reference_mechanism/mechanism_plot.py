"""Rebuild the mechanism figures using archived CSVs. Requires Pillow and a CJK font."""
import csv
from functools import lru_cache
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[4]/"docs/research/diffpure/reference_mechanism"
FOLDER = BASE/"figures"
TABLE = BASE/"results"
INK, SUB, GRID = "#162e44", "#456076", "#dce6ec"
TEAL, AMBER, BLUE, PURPLE = "#008377", "#cf531c", "#236aa6", "#7752b7"


def rows(name):
    with (TABLE/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=32)
def font(size, bold=False):
    default = "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"
    name = os.environ.get("CJK_FONT_BOLD" if bold else "CJK_FONT", default)
    return ImageFont.truetype(name, size)


class Canvas:
    def __init__(self, label, title, size=(1800, 900)):
        self.img = Image.new("RGB", size, "#f5f8fa")
        self.d = ImageDraw.Draw(self.img)
        self.text((46, 44), label, 23, TEAL, bold=True)
        self.text((44, 104), title, 43, bold=True)

    def text(self, pos, label, size, color=INK, anchor="lm", bold=False):
        self.d.text(pos, str(label), font=font(size, bold), fill=color, anchor=anchor)

    def save(self, stem):
        FOLDER.mkdir(exist_ok=True, parents=True)
        self.img.save(FOLDER/(stem+".png"), optimize=True)

    def graph(self, number, title, xlabel, xs, xticks, yticks, series, note, band=None):
        left = 44+number*872
        self.d.rounded_rectangle((left, 172, left+840, 797), 18, fill="white", outline=GRID, width=2)
        self.text((left+32, 217), title, 29, bold=True)
        cx = left+36
        for label, color, _ in series:
            self.d.line((cx, 273, cx+34, 273), fill=color, width=5)
            self.text((cx+44, 273), label, 22, color)
            cx += 75+int(self.d.textlength(label, font=font(22)))
        a, b = left+90, left+787
        y1, y2 = 319, 623
        px = lambda x: a+(x-min(xs))*(b-a)/(max(xs)-min(xs))
        py = lambda y: y2-(y-min(yticks))*(y2-y1)/(max(yticks)-min(yticks))
        if band:
            self.d.rectangle((px(band[0]), y1, px(band[1]), y2), fill="#e1f4ee")
        for t in yticks:
            self.d.line((a, py(t), b, py(t)), fill=GRID, width=2)
            self.text((a-14, py(t)), f"{t:g}", 20, SUB, "rm")
        for t in xticks:
            self.text((px(t), y2+28), t, 20, SUB, "mm")
        for _, color, ys in series:
            assert len(ys) == len(xs)
            points = [(px(x), py(y)) for x, y in zip(xs, ys) if y is not None]
            self.d.line(points, fill=color, width=5, joint="curve")
            for x, y in points:
                self.d.ellipse((x-5, y-5, x+5, y+5), fill="white", outline=color, width=3)
        self.text(((a+b)/2, 694), xlabel, 21, SUB, "mm")
        self.text((left+32, 751), note, 22, INK, bold=True)


def levels():
    values = [r for r in rows("sweep_val") if r["layers"] == "123" and r["method"].startswith("dm_")]
    def curve(name, route="pgd"):
        return [float(r[name]) for r in values if r["route"] == route]
    xs = [int(r["method"][3:]) for r in values if r["route"] == "pgd"]
    assert len(xs) == 12 and sorted(xs) == xs
    c = Canvas("01    /    MSTAR SOC     ·     开发集 413 张     ·     首步估计，逐档重拟合",
               "加噪越强，输入差异越小，干净语义也越难保留")
    axis = ("扩散起始档位", xs, [20, 100, 180, 260, 400, 520, 700, 900])
    c.graph(0, "A     联合特征读出的准确率  (%)", *axis, [0, 20, 40, 60, 80, 100],
            [("干净", TEAL, curve("pct", "clean")), ("固定 PGD", AMBER, curve("pct"))],
            "干净准确率至少 97% 时，选中 220 档。", (180, 260))
    c.graph(1, "B     预测向量的均方误差", *axis, [0, .45, .90, 1.35, 1.8],
            [("干净误差", TEAL, curve("bias")), ("受扰偏移", AMBER, curve("drift")),
             ("总误差", BLUE, curve("mse"))],
            "900 档的两路预测接近，分类已接近随机。", (180, 260))
    c.text((46, 850), "浅色区域标出 180 至 260 档。误差按 512 维干净特征计算，总误差另含交叉项。两路共用同一高斯噪声。", 23, SUB)
    c.save("levels")


def history():
    values, heads = rows("time_state"), rows("time_heads")
    xs = [int(r["step"]) for r in values]
    assert xs == list(range(1, 21))
    field = lambda key: [float(r[key]) if r[key] else None for r in values]
    def correct(head):
        return [int(r["pgd_correct"]) for r in heads if r["readout"] == head]
    c = Canvas("02    /    MSTAR SOC     ·     开发集 413 对     ·     180 档 DDIM-20",
               "反向过程里，含噪状态靠近，预测干净图却逐渐分开")
    axis = ("反向预测序号", xs, [1, 5, 10, 15, 20])
    c.graph(0, "A     干净与受扰路径的差异  (灰度 RMS)", *axis, [0, 2, 4, 6, 8],
            [("含噪状态", TEAL, field("state_rms")), ("预测图", AMBER, field("image_rms")),
             ("同档重启预测图", BLUE, field("restart_rms"))],
            "两路抵消减弱，预测图差异从 1.61 上升到 2.69。")
    c.graph(1, "B     固定 PGD 判对数  (共 413 张)", *axis, [0, 100, 200, 300, 400],
            [("逐时刻拟合", TEAL, correct("time")), ("错用首步读出", PURPLE, correct("first")),
             ("原分类头", AMBER, correct("direct"))],
            "逐时刻拟合后，前三步分别判对 370、371、370 张。")
    c.text((46, 850), "同档重启从原图重新加噪并预测一次。右图对每个时刻分别用 2334 张干净训练图拟合，以排除时刻分布变化的影响。", 23, SUB)
    c.save("history")


if __name__ == "__main__":
    levels()
    history()
