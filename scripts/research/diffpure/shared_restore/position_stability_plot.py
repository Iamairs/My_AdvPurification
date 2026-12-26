"""Visualize correct and incorrect agreement, independent of the model-internal prediction."""
from plots import Canvas, INK, TEAL, SUB, GRID, BLUE, AMBER, read, save


METHODS = (("iso_low", "原低档"), ("shift_equivariant", "循环与平移"),
           ("paired_uniform", "续训 · 两次随机"), ("paired_anchor", "续训 · 保留原位"),
           ("paired_symmetric", "两次随机加一致性"), ("paired_combined", "保留原位加一致性"))
STATES = (("right", "四处全对", TEAL), ("wrong", "固定判成同一错类", AMBER),
          ("mixed", "有对有错", "#7d98b2"), ("none", "全错且错类有变化", "#c5d3e2"))


def figure():
    def records(key):
        rows = read("paired_position_test/"+key)
        archive = {(r["method"], r["route"]): r for r in rows}
        if len(archive) != len(rows) or len(archive) != 18 or any(r["n"] != "2425" for r in rows):
            raise ValueError("Incomplete paired test")
        return archive
    totals, summary = records("stability"), records("overview")
    c = Canvas("MSTAR SOC     /     PGD-20     ·     8/255     ·     每路 2425 张原片     ·     四个位置",
               "四处都判成同一类，有多少次判对了？", (1840, 1300))
    c.text((46, 169), "每条代表同一批原片。对每张输入做四次单独恢复，移回后交给来源分类器。右侧数字均为张数。", 23, SUB)
    for i, (_, desc, color) in enumerate(STATES):
        x = 48+328*i
        c.d.rounded_rectangle((x, 208, x+34, 227), 3, fill=color)
        c.text((x+44, 217), desc, 22, SUB)
    for section, (rt, title) in enumerate((("res8_pgd", "ResNet-18"), ("mob8_pgd", "MobileNet-v1"))):
        top = 260+445*section
        c.d.rounded_rectangle((36, top, 1804, top+426), 15, fill="white", outline=GRID, width=2)
        c.text((70, top+47), title, 26, INK, bold=True)
        c.text((394, top+47), "四处判定的分布", 23, SUB)
        headings = [(1080, "原位对", INK), (1220, "四处对", TEAL), (1360, "固定错", AMBER),
                    (1510, "语义全对", BLUE), (1680, "均纠正且保真", TEAL)]
        for x, name, color in headings:
            c.text((x, top+47), name, 22, color, "mm", True)
        for k, (method, desc) in enumerate(METHODS):
            v, z = totals[method, rt], summary[method, rt]
            y = top+108+k*54
            if (v["right"] != z["all_correct"] or v["origin"] != z["correct"]
                    or sum(int(v[key]) for key, _, _ in STATES) != 2425
                    or int(v["wrong"])+int(v["right"])+int(z["changed"]) != 2425):
                raise ValueError("Counts disagree")
            c.text((70, y), desc, 23, INK, bold=k == 1)
            if k == 2:
                c.d.line((64, y-27, 1775, y-27), fill=GRID, width=2)
            x = 394
            for key, _, color in STATES:
                end = x+590*int(v[key])/2425
                if end > x:
                    c.d.rectangle((x, y-11, end, y+11), fill=color)
                x = end
            for (cx, _, color), count in zip(headings, (v["origin"], v["right"], v["wrong"],
                                                          z["all_semantic"], z["all_joint"])):
                c.text((cx, y), count, 25, color, "mm", True)
    a, b = [summary["iso_low", rt]["damaged"] for rt in ("res8_pgd", "mob8_pgd")]
    c.text((46, 1190), f"最后一列要求干净图判对、受扰时出错，再在四个位置均判回且每次五项保真均改善。原本受损分别为 {a} 和 {b} 张。", 22, SUB)
    c.text((46, 1241), "语义全对只读同一模型内部的预测。两次随机和保留原位是训练时的安排。评估始终只读单次恢复图，不做多位置集成。", 22, SUB)
    save(c, "position_stability")


if __name__ == "__main__":
    figure()
