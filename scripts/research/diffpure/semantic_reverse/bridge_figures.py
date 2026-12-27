"""Two deterministic summaries and an example chosen by median distance before reading its predictions."""
import argparse
import statistics
from pathlib import Path

from PIL import Image

import figures as chart
from figures import Canvas, INK, TEAL, AMBER, BLUE, GRID, SUB
import summarize as tables


def graphs():
    direction = tables.rows("pilot/direction_gpu/summary")
    path = tables.rows("pilot/tables/scaled_trajectory")
    steps = [1, 5, 10, 15, 20]
    old = {(r["method"], int(r["step"])): r for r in path if r["route"] == "old"}

    def curve(method, key):
        return [float(old[method, k][key]) for k in steps]

    canvas = Canvas("01    /    MSTAR  SOC     ·     413 张开发原片     ·     20 档，正号噪声分支     ·     末图校正前",
                    "给定理想状态，预测误差缩小。沿模型自己的轨迹，误差仍然很大")
    canvas.graph(0, "A     旧 R 来源，与干净轨迹的误差（灰度 RMS）", "反向更新次数",
                 steps, steps, [0, 2, 4, 6, 8],
                 [("理想状态下预测", TEAL, curve("C", "paired_x0")),
                  ("C 自由运行", AMBER, curve("C", "free_x0")),
                  ("未训练自由运行", BLUE, curve("base", "free_x0"))],
                 "每一步都用同一噪声下冻结模型处理干净图的预测作参照。")
    pct = list(range(0, 101, 10))
    lookup = {(r["route"], r["method"]): int(r["correct"]) for r in direction}
    canvas.graph(1, "B     沿目标直线移动后，来源分类器能判回几张？", "到同噪声干净目标的路程（%）",
                 pct, [0, 20, 40, 60, 80, 100], [0, 100, 200, 300, 413],
                 [(label, color, [lookup[rt, f"target_{v:03d}"] for v in pct])
                  for rt, label, color in (("pgd", "当前 R", BLUE), ("old", "旧 R", AMBER))],
                 "C 实际改动在这条直线上的平均投影只走了 6.8% 和 4.5%。")
    canvas.text((49, 847), "左图使用单条正号分支。右图使用正反末图均值，沿线插值需要真实干净配对，仅作诊断。", 24, SUB)
    chart.save(canvas, "pilot_mechanism")


def margins():
    rows = tables.rows("pilot/tables/same_chips")
    index = {(r["reader"], r["route"], r["method"]): r for r in rows}
    canvas = Canvas("03    /    MSTAR  SOC     ·     仅对比同一分类器在两种来源都判错的配对原片",
                    "同一批原片换个扰动来源，C 的直接输出为什么就能判回？", (1690, 856))
    inputs = [("res", "当前 R", "pgd", "old"), ("other", "旧 R", "old", "pgd")]
    colors = [AMBER, BLUE, TEAL]
    keys = ["raw", "C", "C_fit"]
    left, right = 416, 1298

    def x(v):
        return left+(v+40)*(right-left)/55

    for a, label, col in zip((86, 368, 744), ("受扰输入", "C 直接输出", "C 加末图校正"), colors):
        canvas.d.ellipse((a-7, 158, a+7, 172), fill=col)
        canvas.text((a+20, 165), label, 23, col, bold=True)
    for i, (reader, label, own, alt) in enumerate(inputs):
        y = 201+254*i
        canvas.d.rounded_rectangle((40, y, 1650, y+238), 16, fill="white", outline=GRID, width=2)
        n = index[reader, own, "raw"]["n"]
        canvas.text((71, y+38), f"{label} 读图    ·    {n} 张", 25, INK, bold=True)
        canvas.text((1465, y+38), "判回数   C  /  加校正", 21, INK, "mm", True)
        for t in range(-40, 11, 10):
            canvas.d.line((x(t), y+57, x(t), y+210), fill=SUB if t == 0 else GRID, width=2)
            canvas.text((x(t), y+38), t, 19, SUB, "mm")
        for r, source in enumerate((own, alt)):
            v = y+93+r*84
            rec = [index[reader, source, m] for m in keys]
            vals = [float(q["gap"]) for q in rec]
            canvas.text((74, v), "自身来源" if r == 0 else "另一版 R 来源", 24, bold=True)
            canvas.d.line((x(min(vals)), v, x(max(vals)), v), fill="#a5becf", width=4)
            for k, (val, color) in enumerate(zip(vals, colors)):
                px = x(val)
                canvas.d.ellipse((px-8, v-8, px+8, v+8), fill=color)
                offset = 25 if k == 1 else -23
                canvas.d.rectangle((px-36, v+offset-12, px+36, v+offset+12), fill="white")
                canvas.text((px, v+offset), f"{val:+.1f}", 20, color, "mm", True)
            canvas.text((1465, v), rec[1]["repaired"]+"     /     "+rec[2]["repaired"], 26, INK, "mm", True)
    canvas.text((46, 746), "横轴为真类减最强错误类别的平均分数，越靠右越好。每张图的分数超过零才判对。", 24, INK, bold=True)
    canvas.text((46, 803), "每个面板固定读者与原片。各模型的分数尺度不同，仅在同一面板中比较。两种来源均为固定 PGD-10。", 22, SUB)
    chart.save(canvas, "pilot_margins")


def example():
    import torch
    import bridge_generate as gen
    from bridge_generate import s

    table = tables.rows("pilot/scores/items")
    by_key = {(r["sample"], r["route"], r["method"]): r for r in table}
    choices = [r for r in table if r["method"] == "C" and r["route"] == "old"]
    if len(choices) != 413:
        raise ValueError("Wrong number of development candidates")
    middle = statistics.median(float(q["rmse"]) for q in choices)
    i = min(range(len(choices)), key=lambda a: abs(float(choices[a]["rmse"])-middle))
    sid = choices[i]["sample"]
    j = i//s.BS*s.BS
    ids = [r["sample"] for r in choices[j:j+s.BS]]
    labels = torch.tensor([int(r["label"]) for r in choices[j:j+s.BS]])
    targets = s.read(s.DOC/"shared_val.json")["classes"]
    target = targets[int(choices[i]["label"])]
    images = {}
    for g in ("A", "B", "C"):
        part = gen.load(*gen.metadata(g), j, ids, labels)
        for rt, variants in part["images"].items():
            for k, z in variants.items():
                images[rt, k] = z[i-j, 0]
    canvas = Canvas(f"02    /    MSTAR  SOC    ·    {Path(sid).stem}    ·    真实类别  {target}    ·    旧 R 读图",
                    "同一张车图，低噪声路径保留了哪些差异？", (1790, 1060))
    categories = [("raw", "输入"), ("base", "20 档未训练"), ("B", "B 常量"),
                  ("C", "C 本图语义"), ("C_fit", "C 加末图校正"), ("fresh", "180 档加校正")]
    canvas.d.rounded_rectangle((36, 166, 1754, 910), 16, fill="white", outline=GRID, width=2)
    for k, label in enumerate(["干净", "受扰", "输出差"]):
        canvas.text((65, 318+222*k), label, 23, INK, bold=True)
    for col, (name, title) in enumerate(categories):
        x = 278+col*249
        canvas.text((x, 208), title, 24, INK, "mm", True)
        a, b = [images[rt, name] for rt in ("clean", "old")]
        for m, z in enumerate([a, b, .5+4*(b-a)]):
            y = 237+222*m
            image = Image.fromarray((255*z.clamp(0, 1)).round().byte().numpy())
            canvas.img.paste(image.resize((172, 172), Image.Resampling.NEAREST), (x-86, y))
            if m < 2:
                r = by_key[sid, ("clean", "old")[m], name]
                pred = targets[int(r["other"])]
                text = f"{pred}   误差 {float(r['rmse']):.2f}"
                canvas.text((x, y+194), text, 19, TEAL if pred == target else AMBER, "mm", True)
            else:
                rms = float((b-a).square().mean().sqrt())*255
                canvas.text((x, y+194), f"两路差异 {rms:.2f}", 20, SUB, "mm")
    canvas.text((48, 953), "选取旧 R 来源中 C 对原片的 RMSE 位于中位数的样本，未按分类结果筛选。绿字为判对，橙字为判错。", 23, INK)
    canvas.text((48, 1006), "前两行的误差均以真实干净原片为准。末行显示受扰减干净的差，放大 4 倍，灰色为零。数值为灰度 RMS。", 22, SUB)
    chart.save(canvas, "pilot_example")
    print("sample", i, sid, middle)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--example", action="store_true")
    args = p.parse_args()
    graphs()
    margins()
    if args.example:
        example()
