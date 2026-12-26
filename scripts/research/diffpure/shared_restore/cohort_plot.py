"""Visualize joint recovery after changing the strength or vehicle serial."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, read, save


def draw():
    rows = read("generalization/primary/comparison/repair")
    val = {(x["route"], x["serial"]): x for x in rows if x["method"] == "integrated"}
    c = Canvas("16    /    单主干     ·     同一 R 来源     ·     固定参数与 8/255 修正上限",
               "换扰动强度或车号后，读图纠正与原片保真还能同时成立吗？", (1800, 1040))
    c.d.rounded_rectangle((44, 170, 843, 825), 18, fill="white", outline=GRID, width=2)
    c.d.rounded_rectangle((867, 170, 1756, 825), 18, fill="white", outline=GRID, width=2)
    c.text((76, 222), "同一批 SOC 图    /    每组 2425 张", 27, bold=True)
    c.text((76, 273), "R 从干净判对、输入判错，到恢复后判对的图像数", 22, SUB)
    for i, (name, label) in enumerate((("res8_pgd", "PGD   8/255"), ("res4_pgd", "PGD   4/255"),
                                       ("res8_autoattack", "AA      8/255"), ("res4_autoattack", "AA      4/255"))):
        row = val[name, "all"]
        y = 357 + i*113
        fixed, both, worse = [int(row[k]) for k in ("r_fixed", "r_fixed_two", "r_fixed_worse")]
        for x, msg, color in [(76, label, INK), (264, f"纠正 {fixed}", BLUE),
                              (436, f"两项均好 {both}", TEAL), (636, f"误差增 {worse}", AMBER)]:
            c.text((x, y-18), msg, 21, color, bold=True)
        for n, hue in ((fixed, "#b7c8db"), (both, TEAL)):
            c.d.rectangle((78, y+14, 78+n*.465, y+35), fill=hue)
        if worse:
            c.d.rectangle((78+(fixed-worse)*.465, y+14, 78+fixed*.465, y+35), fill=AMBER)
    c.text((78, 772), "灰蓝部分表示 RMSE 未增加，但两项未同时变好。", 21, SUB)
    c.text((900, 222), "七个其他车号    /    PGD-20，3569 张", 27, bold=True)
    c.text((900, 273), "分别统计 R 和至少两名外部模型确实受损的图像", 22, SUB)
    xs = [990, 1153, 1358, 1594]
    for x, name, color in zip(xs, ("车号", "张数", "R 纠正 / 受损", "外部联合 / 受损"),
                              (SUB, SUB, BLUE, TEAL)):
        c.text((x, 344), name, 22, color, "mm", True)
    keys = sorted(k for r, k in val if r == "pgd" and k != "all")
    for j, k in enumerate([*keys, "all"]):
        row = val["pgd", k]
        y = 396+j*54
        if k == "all":
            c.d.rounded_rectangle((888, y-26, 1733, y+26), 8, fill="#ecf7f5")
        cells = [k if k != "all" else "全部", row["n"], row["r_fixed"]+" / "+row["r_damaged"],
                 row["joint_two"]+" / "+row["two_damaged"]]
        for x, value, hue in zip(xs, cells, (INK, SUB, BLUE, TEAL)):
            c.text((x, y), value, 23, hue, "mm", k == "all")
    c.text((46, 883), "两项指灰度 RMSE 降低、SSIM 提高。右侧的外部联合还要求同图至少两个外部模型在干净原片正确、受扰后错误、恢复后判对且特征更近。", 21, SUB)
    c.text((46, 942), "异车号数据只含 BMP2 和 T72，沿用十分类读者。两项改善不包含主表对强区、附近弱区和局部对比的额外要求。", 22, SUB)
    save(c, "cohort")


if __name__ == "__main__":
    draw()
