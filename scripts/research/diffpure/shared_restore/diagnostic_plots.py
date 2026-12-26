"""Descriptive control plots. Render only from the published development tables."""
import plots as p

BLUE, TEAL, AMBER, INK, SUB, GRID = p.BLUE, p.TEAL, p.AMBER, p.INK, p.SUB, p.GRID


def directions():
    table = {(r["route"], r["method"], r["part"]): r for r in p.read("surgery/scores")}
    names = [("pair", "20 步重生成后校正"), ("short", "8 档估计后强校正"), ("shuffle", "错配首步语义"),
             ("spatial", "有界局部读出"), ("agree", "局部读出再按一致性校正")]
    c = p.Canvas("03    /    MSTAR SOC     ·     开发组 413 张     ·     仅用于解释的干净像素干预",
                 "校正在当前模型上有效，换一套权重后收益取决于输入来源")
    for j, (rt, reader, title) in enumerate([("pgd", "res", "A     当前权重读取当前来源"),
                                            ("old", "other", "B     旧版权重读取旧版来源")]):
        x = 44+872*j
        c.d.rounded_rectangle((x, 172, x+840, 797), 18, fill="white", outline=GRID, width=2)
        c.text((x+30, 218), title, 30, bold=True)
        a, b = x+355, x+745
        for k, (color, label) in enumerate([(BLUE, "完整改动"), (TEAL, "仅保留朝真值且不过量的改动")]):
            x0 = x+32+205*k
            c.d.rectangle((x0, 269, x0+22, 282), fill=color)
            c.text((x0+34, 275), label, 22, color)
        for t in (0, 100, 200, 300, 400):
            pos = a+(b-a)*t/413
            c.d.line((pos, 345, pos, 755), fill=GRID, width=2)
            c.text((pos, 323), t, 20, SUB, "mm")
        for i, (name, label) in enumerate(names):
            y = 380+i*82
            c.text((x+30, y), label, 22, bold=i in (0, 4))
            for k, (part, color) in enumerate([("full", BLUE), ("toward", TEAL)]):
                v = int(table[rt, name, part][reader])
                end = a+v*(b-a)/413
                cy = y-14+29*k
                if v:
                    c.d.rectangle((a, cy-8, end, cy+8), fill=color)
                c.text((end+9, cy), v, 21, color, bold=True)
    c.text((46, 850), "横轴为正确张数。两套 ResNet-18 各自读取针对自身的固定 PGD-10，旧版权重参与了部分训练数据的生成，结果仅作开发诊断。", 23, SUB)
    p.save(c, "transfer_gap")


def frequency():
    table = p.read("bands/scores")
    levels = sorted({int(r["start"]) for r in table})
    xs = list(range(len(levels)))
    c = p.Canvas("04    /    MSTAR SOC     ·     开发组 413 张     ·     正交频带分析",
                 "越充分消除原扰动，不一定越接近同一张干净图")
    for j, (rt, title) in enumerate([("pgd", "A     当前权重来源"), ("old", "B     旧版权重来源")]):
        series = []
        for method, color, name in (("pair", AMBER, "DDIM 校正"), ("short", BLUE, "8 档强校正"),
                                    ("spatial", TEAL, "局部读出")):
            group = [r for r in table if r["route"] == rt and r["method"] == method]
            if [int(r["start"]) for r in group] != levels:
                raise ValueError("Inconsistent band order")
            series.append((name, color, [float(r["removed"]) for r in group]))
        c.graph(j, title+"的改动投影系数", "频段序号（从直流至最高频）", xs, xs, [-.5, 0., .5, 1., 1.5], series,
                ["局部读出降低各频段误差，DDIM 各频段误差增加。", "旧版来源的 8 档强校正在中频只消除少量残差。"][j])
    c.text((46, 850), "DCT 径向索引分界为 0、1、8、16、32、64、128、200。投影系数 1 代表沿真实误差方向的分量恰好抵消，仍可能有较大正交改动。", 23, SUB)
    p.save(c, "frequency")


if __name__ == "__main__":
    directions()
    frequency()
