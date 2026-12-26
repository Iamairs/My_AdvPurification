"""Paired image-only results for the same query and for independent source archives."""
import argparse
from pathlib import Path

import cross_reader as cross
import freeze
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save

LAYOUT = (("raw", "输入"), ("ddim", "无引导 DDIM"), ("pair", "正反引导 DDIM"),
          ("agree", "局部 + 外部校正"), ("balanced", "放大 + 外部校正"),
          ("pixel", "单主干 · 图像损失"), ("integrated", "单主干 · 主方案"), ("recognition", "同权重 · 放大"))
BLUE_BG, TEAL_BG = "#e9f4fd", "#e7f6f1"


def index(folder, name, keys):
    rows = read("cross_reader/"+folder+"/"+name)
    items = {tuple(row[k] for k in keys): row for row in rows}
    if len(items) != len(rows):
        raise ValueError(f"Duplicated key in {name}")
    return items


def color(method):
    if method == "integrated":
        return TEAL
    if method == "recognition":
        return PURPLE
    return INK


def label(c, y, method, name, x=68):
    c.text((x, y), name, 23, color(method), bold=method in ("recognition", "integrated"))


def bars(c, x, y, width, value, shade):
    if not 0 <= value <= 100:
        raise ValueError("Invalid percentage")
    c.d.rounded_rectangle((x, y-11, x+width, y+11), 4, fill="#edf2f5")
    if value > .2:
        c.d.rounded_rectangle((x, y-10, x+width*value/100, y+10), 3, fill=shade)
    c.text((x+width+85, y), f"{value:.2f}", 22, shade, "rm", True)


def transfer(tag):
    data = index(tag, "overview", ("source", "route", "method"))
    c = Canvas("12    /    MSTAR SOC     ·     固定 8/255 输入     ·     每路 2425 张",
               "四个外部模型的平均准确率，取决于输入来自谁", (1800, 1110))
    c.d.rounded_rectangle((44, 168, 1756, 933), 18, fill="white", outline=GRID, width=2)
    for j, (atk, name) in enumerate((("pgd", "PGD-20"), ("autoattack", "AutoAttack"))):
        start = 336+j*707
        c.text((start+327, 216), name, 28, INK, "mm", True)
        for k, (code, title) in enumerate((("same", "同一 R 来源图"), ("own", "各自来源图"))):
            x = start+341*k
            shade = BLUE if not k else TEAL
            c.text((x+148, 278), title+"  (%)", 23, shade, "mm", True)
            for i, (method, desc) in enumerate(LAYOUT):
                y = 344+74*i
                if j == 0 and k == 0:
                    label(c, y, method, desc)
                item = data[code, atk, method]
                bars(c, x, y, 222, float(item["external"]), shade)
    c.text((68, 278), "图像输出", 24, bold=True)
    c.d.line((1020, 195, 1020, 891), fill=GRID, width=2)
    c.text((46, 982), "同一 R 来源图由四个外部模型共享。各自来源图由对应的 MobileNet、ViT、Swin、VGG 分别读取，再平均四个准确率。", 22, SUB)
    c.text((46, 1034), "R 指训练教师 ResNet-18。整张表只读取保存的浮点图像，不采用语义头给出的类别。固定存档无法验证针对完整系统的自适应鲁棒性。", 22, SUB)
    save(c, "transfer")


def repair(tag):
    data = index(tag, "same_repair", ("attack", "method", "readers"))
    c = Canvas("13    /    MSTAR SOC     ·     统一由 ResNet-18 生成的输入     ·     四个外部模型",
               "同一张恢复图让几个受损模型重新认对目标", (1800, 1130))
    for j, (atk, name) in enumerate((("pgd", "A     PGD-20"), ("autoattack", "B     AutoAttack"))):
        x = 44+872*j
        c.d.rounded_rectangle((x, 165, x+840, 924), 16, fill="white", outline=GRID, width=2)
        c.text((x+30, 210), name, 27, bold=True)
        a = data[atk, "raw", "external4"]
        c.text((x+30, 266), f'至少一名受损 {a["single_damage"]} 张，至少两名受损 {a["two_damage"]} 张', 22, SUB)
        headings = ("图像输出", "五项改善", "≥ 3 读对¹", "≥ 1 纠错²", "≥ 2 纠错²")
        positions = [x+30, x+341, x+474, x+607, x+740]
        for k, text in enumerate(headings):
            c.text((positions[k], 334), text, 21, SUB, "mm" if k else "lm", True)
        for row, (method, desc) in enumerate(LAYOUT[1:]):
            y = 407+71*row
            if method == "integrated":
                c.d.rounded_rectangle((x+14, y-30, x+826, y+30), 7, fill=TEAL_BG)
            label(c, y, method, desc, x+30)
            r = data[atk, method, "external4"]
            for k, key in enumerate(("five", "right_and_closer", "repaired_once", "repaired_twice")):
                c.text((positions[k+1], y), int(r[key]), 25, TEAL if k == 3 else color(method), "mm", True)
    c.text((47, 970), "所有列均要求 RMSE、SSIM、强区、弱区和局部对比误差在同一图上改善。每路 2425 张，表格为满足条件的图像数。", 22, SUB)
    c.text((47, 1020), "¹ 对应读者判对且特征更接近该实例干净原图，含原先已判对的情况。", 22, SUB)
    c.text((47, 1070), "² 每个计入的读者都必须在干净图判对、受扰后判错、恢复后判对，且其特征更接近同图干净特征。", 22, SUB)
    save(c, "repair")


def necessity():
    data = index("isolate", "overview", ("source", "route", "method"))
    stat = index("isolate", "own_repair", ("attack", "method", "readers"))
    rows = (("image", "只做图像恢复"), ("read", "加语义预测"), ("low", "再加低档反馈"),
            ("both", "双档训练，低档反馈"), ("early", "双档训练，高档反馈"),
            ("scratch", "随机初值，有噪声任务"), ("noscore", "扩散初值，无噪声任务"),
            ("plain", "随机初值，无噪声任务"), ("color", "仅合成噪声配对"))
    c = Canvas("14    /    共同网络结构     ·     各组 6000 步更新     ·     同步监督项在各对比中保持一致",
               "哪些训练任务对图像被独立模型利用有帮助", (1800, 1120))
    c.d.rounded_rectangle((44, 170, 1756, 917), 18, fill="white", outline=GRID, width=2)
    for j, (attack, name) in enumerate((("pgd", "PGD-20"), ("autoattack", "AutoAttack"))):
        start = 443+650*j
        c.text((start+270, 218), name, 28, bold=True, anchor="mm")
        for i, title in enumerate(("R 读图", "外部读图", "五项改善", "联合纠正")):
            c.text((start+i*151, 278), title, 23, SUB, "mm", True)
        for i, (k, desc) in enumerate(rows):
            m, y = "iso_"+k, 346+63*i
            if j == 0:
                c.text((77, y), desc, 23, TEAL if k == "low" else INK, bold=k == "low")
            row, full = data["own", attack, m], stat[attack, m, "external4"]
            for t, value in enumerate((row["res"], row["external"], full["five"], full["repaired_five_closer"])):
                c.text((start+t*151, y), f"{float(value):.2f}", 25, TEAL if k == "low" else INK, "mm", k == "low")
    c.text((46, 965), "单位为 %，各读者只读自身来源。后三列先按每路 2425 张计算，再平均四个外部读者。联合纠正要求同一读者恢复判对、特征更近且五项改善。", 21, SUB)
    c.text((46, 1019), "高亮行为扩散初值、有噪声任务、低档自反馈。第 6 到第 9 行都用低档自反馈。各组保留配对图像损失和教师分布监督。", 22, SUB)
    c.text((46, 1070), "随机初值未做扩散预训练，更新步数只统计本轮训练。每组一个训练种子。", 22, SUB)
    save(c, "necessity")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    meta = freeze.read(cross.tables.DOC.parents[4]/p.parse_args().plan)
    if meta["tag"] == "primary":
        transfer(meta["tag"])
        repair(meta["tag"])
    elif meta["tag"] == "isolate":
        necessity()
    else:
        p.error("Use primary or isolate")
