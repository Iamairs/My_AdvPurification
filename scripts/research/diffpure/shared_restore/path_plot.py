"""One diagram contrasting feature readout, actual image corrections and fidelity."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


def path_figure():
    dev = {r["method"]: r for r in read("trajectory_val/scores") if r["route"] == "pgd"}
    valid = [dev["path_bridge"+key] for key in ("_one", "_two", "")]
    overview = {(r["route"], r["method"]): r for r in read("cross_reader/trajectory/overview")
                if r["source"] == "own"}
    strict = {(r["attack"], r["method"]): r for r in read("cross_reader/trajectory/own_repair")
              if r["readers"] == "external4"}
    c = Canvas("15    /    同一 U-Net     ·     固定 8/255 输入     ·     配对残差路径",
               "同一权重从一步改为四步，更多图像改善，读图判对更少", (1800, 1050))
    c.d.rounded_rectangle((44, 170, 861, 858), 18, fill="white", outline=GRID, width=2)
    c.d.rounded_rectangle((886, 170, 1756, 858), 18, fill="white", outline=GRID, width=2)
    c.text((76, 222), "开发集  ·  当前 R 来源的 413 张 PGD-10", 27, bold=True)
    c.text((76, 268), "首个向量读对 407 张，实际改动 RMS 逐步减小", 22, SUB)
    ys = lambda val: 700-350*val/413
    xs = [158, 423, 688]
    for v in (0, 100, 200, 300, 400):
        h = ys(v)
        c.d.line((135, h, 795, h), fill=GRID, width=2)
        c.text((120, h), v, 19, SUB, "rm")
    for x, row in zip(xs, valid):
        c.text((x, 740), row["steps"]+" 步", 24, INK, "mm", True)
        c.text((x, 788), "RMS  "+f"{float(row['displacement']):.2f}", 22, SUB, "mm")
    for key, title, hue, offset in (("last", "末次向量", BLUE, -23), ("correct", "读图判对", AMBER, 25),
                                    ("five", "五项改善", TEAL, -23)):
        values = [int(v[key]) for v in valid]
        points = [(x, ys(y)) for x, y in zip(xs, values)]
        c.d.line(points, fill=hue, width=5, joint="curve")
        for (x, y), v in zip(points, values):
            c.d.ellipse((x-8, y-8, x+8, y+8), fill=hue)
            dy = -offset if x == xs[0] and key != "last" else offset
            c.text((x, y+dy), v, 23, hue, "mm", True)
        c.text((713, points[-1][1]), title, 21, hue, bold=True)
    c.text((919, 222), "测试集  ·  四个外部模型各读自身来源", 27, bold=True)
    c.text((919, 268), "每模型 2425 张，先按各自来源计算再取四模型均值", 22, SUB)
    columns = (1232, 1414, 1612)
    for x, title in zip(columns, ("读图判对", "五项改善", "严格纠正")):
        c.text((x, 338), title+" %", 22, SUB, "mm", True)
    names = (("path_bridge_one", "一步"), ("path_bridge", "四步"), ("path_bridge_fixed", "四步固定提示"))
    for j, (attack, name) in enumerate((("pgd", "PGD-20"), ("autoattack", "AutoAttack"))):
        top = 384+234*j
        c.text((923, top), name, 23, PURPLE, bold=True)
        for i, (method, desc) in enumerate(names):
            y = top+54+i*59
            if i == 1:
                c.d.rounded_rectangle((907, y-26, 1734, y+26), 8, fill="#ecf7f5")
            c.text((924, y), desc, 22, INK, bold=i == 1)
            row, aux = overview[attack, method], strict[attack, method]
            for x, value, hue in zip(columns, (row["external"], aux["five"], aux["repaired_five_closer"]),
                                     (AMBER, TEAL, INK)):
                c.text((x, y), f"{float(value):.2f}", 26, hue, "mm", True)
    c.text((46, 915), "左图的向量来自最后一次更新前的预测，判别用 R 的线性头。读图由完整分类器完成。RMS 按 0 到 255 灰度计算。", 22, SUB)
    c.text((46, 974), "右图的严格纠正要求同一读者在干净原片正确、受扰后错误、恢复后正确且特征更近，同时满足五项灰度保真改善。", 22, SUB)
    save(c, "trajectory")


if __name__ == "__main__":
    path_figure()
