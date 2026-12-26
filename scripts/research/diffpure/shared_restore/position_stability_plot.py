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


def quality_figure():
    name = "paired_anchor"
    join = {r["route"]: r for r in read("paired_position_test/handoff") if r["method"] == name}
    check = {(r["route"], r["metric"]): r for r in read("paired_position_test/conditional_quality")
             if r["method"] == name and r["group"] == "right"}
    metrics = (("rmse", "全图 RMSE"), ("ssim", "SSIM"), ("stable_rmse", "强区误差"),
               ("dark_rmse", "弱区误差"), ("contrast_rmse", "局部对比"))
    c = Canvas("MSTAR SOC     /     保留一次原位训练     ·     PGD-20     ·     8/255     ·     各自来源",
               "四处语义都对、读图也都判回，像素恢复得怎样？", (1840, 1100))
    c.text((46, 171), "先限定原片正确、受扰后错误，再要求内部语义和来源分类器在四个位置都判对。下方按各自入选的原片数计算。", 23, SUB)
    for i, (color, label) in enumerate(((TEAL, "四处均改善"), ("#c5d3e2", "其余情况"), (AMBER, "四处均恶化"))):
        x = 48+260*i
        c.d.rounded_rectangle((x, 212, x+34, 229), 3, fill=color)
        c.text((x+44, 219), label, 22, SUB)
    for i, (rt, title) in enumerate((("res8_pgd", "ResNet-18"), ("mob8_pgd", "MobileNet-v1"))):
        v = join[rt]
        n, joint = int(v["right"]), int(v["joint"])
        x = 36+892*i
        c.d.rounded_rectangle((x, 270, x+874, 941), 16, fill="white", outline=GRID, width=2)
        c.text((x+32, 323), title, 30, INK, bold=True)
        c.text((x+835, 323), f"入选  {n}  张", 27, BLUE, "rm", True)
        c.text((x+32, 387), f'原本受损  {v["eligible"]}   →   四处语义全对  {v["common"]}   →   读图也全对  {n}', 22, SUB)
        c.d.line((x+26, 428, x+848, 428), fill=GRID, width=2)
        for cx, label, color in ((679, "改善数", TEAL), (792, "恶化数", AMBER)):
            c.text((x+cx, 474), label, 21, color, "mm", True)
        for j, (metric, label) in enumerate(metrics):
            y = 532+65*j
            z = check[rt, metric]
            a, b = int(z["four"]), int(z["four_worse"])
            if int(z["support"]) != n or not (0 <= joint <= a <= n-b <= n):
                raise ValueError("Invalid quality breakdown")
            c.text((x+32, y), label, 23, INK)
            cursor = x+183
            for count, color in ((a, TEAL), (n-a-b, "#c5d3e2"), (b, AMBER)):
                end = cursor+412*count/n
                if count:
                    c.d.rectangle((cursor, y-11, end, y+11), fill=color)
                cursor = end
            c.text((x+679, y), a, 25, TEAL, "mm", True)
            c.text((x+792, y), b, 25, AMBER, "mm", True)
        c.d.line((x+26, 841, x+848, 841), fill=GRID, width=2)
        c.text((x+32, 889), "五项在四处同时改善", 24, INK, bold=True)
        c.text((x+835, 889), f"{joint} / {n}      {100*joint/n:.2f}%", 28, TEAL, "rm", True)
    c.text((46, 986), "相对各自受扰输入比较。SSIM 越高越好，其余四项均为相对干净原片的误差，越低越好。每条完整长度代表该列入选原片。", 22, SUB)
    c.text((46, 1038), "两列使用不同的受扰版本，筛选后的原片集合也不同。此图用于定位联合指标损失，不能据此比较分类器本身的强弱。", 22, SUB)
    save(c, "position_handoff")


def cross_figure():
    def selected(name):
        return [r for r in read("paired_position_test/matched_"+name) if r["method"] == "paired_anchor"
                and r["cohort"] == "damaged_semantic"]
    sources = selected("inputs")
    gaps = {(r["route"], r["reader"]): r for r in selected("margins")}
    if len(sources) != 2 or len(gaps) != 4 or len({r["n"] for r in [*sources, *gaps.values()]}) != 1:
        raise ValueError("Check matched cohort")
    n = int(sources[0]["n"])
    diff = next(r for r in selected("changes") if r["metric"] == "both")
    c = Canvas(f"MSTAR SOC     /     保留一次原位训练     ·     PGD-20     ·     8/255     ·     同一批 {n} 张",
               "固定原片和两个读图模型，只换受扰图的来源", (1840, 1150))
    c.text((46, 169), "两模型在原片都判对，在两种受扰版本上都判错。恢复模型对两版本、四个位置的内部语义始终判对。", 23, SUB)
    for i, (color, label) in enumerate(((TEAL, "四次都判回的比例"), (AMBER, "原位判回所需分数比例"), (BLUE, "原位实际恢复的分数比例"))):
        x = 48+410*i
        c.d.rounded_rectangle((x, 212, x+34, 229), 3, fill=color)
        c.text((x+44, 219), label, 22, SUB)
    for i, row in enumerate(sources):
        x = 36+i*892
        rt = row["route"]
        c.d.rounded_rectangle((x, 270, x+874, 964), 16, fill="white", outline=GRID, width=2)
        c.text((x+32, 323), {"res8_pgd": "R 来源的输入", "mob8_pgd": "M 来源的输入"}[rt], 30, INK, bold=True)
        c.text((x+840, 322), f'输入 RMSE  {float(row["rmse"]):.2f}', 22, SUB, "rm")
        for j, (reader, title) in enumerate((("res", "R 读图"), ("mob", "M 读图"))):
            y = 411+216*j
            z = gaps[rt, reader]
            c.text((x+32, y), title, 26, INK, bold=True)
            count = int(row[reader])
            if count > int(z["positive"]) or count > n:
                raise ValueError("Four-position intersection exceeds the origin")
            c.d.rounded_rectangle((x+205, y-10, x+636, y+10), 4, fill="#ecf1f5")
            c.d.rectangle((x+205, y-10, x+205+431*count/n, y+10), fill=TEAL)
            c.text((x+840, y), f"{count} / {n}", 28, TEAL, "rm", True)
            for k, (metric, label, color) in enumerate((("needed", "过线需恢复", AMBER), ("restored", "实际恢复", BLUE))):
                p = float(z[metric])
                if not 0 <= p <= 1.5:
                    raise ValueError("Check fraction axis")
                cy = y+57+46*k
                c.text((x+32, cy), label, 22, SUB)
                c.d.rectangle((x+205, cy-7, x+636, cy+7), fill="#ecf1f5")
                c.d.rectangle((x+205, cy-7, x+205+431*p/1.5, cy+7), fill=color)
                c.d.line((x+492, cy-12, x+492, cy+12), fill=INK, width=2)
                c.text((x+836, cy), f"{p*100:.1f}%", 25, color, "rm", True)
            c.d.line((x+28, y+161, x+844, y+161), fill=GRID, width=2)
        c.text((x+32, 856), "两个模型四次均判回", 24, INK)
        c.text((x+836, 856), row["both"]+" 张", 27, TEAL, "rm", True)
        c.text((x+32, 916), "再要求每次五项保真都改善", 24, INK)
        c.text((x+836, 916), row["both_five"]+" 张", 27, TEAL, "rm", True)
    c.text((46, 1016), f'R 为 ResNet-18，M 为 MobileNet-v1。两种来源下同时满足两个模型四处都判回的原片共 {diff["common"]} 张。', 22, SUB)
    c.text((46, 1062), "橙色与蓝色取逐图比例的中位数，满条为 150%，竖线标出干净原片的 100%。分数是正确类相对最高错误类的差值。", 22, SUB)
    c.text((46, 1105), "绿色满条表示全部入选原片。各模型的分类分数刻度不同，原位的分数变化和四处判回的张数分别统计。", 22, SUB)
    save(c, "position_sources")


if __name__ == "__main__":
    figure()
    quality_figure()
    cross_figure()
