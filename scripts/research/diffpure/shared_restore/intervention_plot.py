"""Paired, post-hoc intervention checks. No intervention uses training or prediction to choose a region."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


def draw():
    def records(key):
        return [r for source in ("integrated", "reference")
                for r in read(f"explain/primary_{source}/"+key)]
    scores = {(r["method"], r["reader"]): r for r in records("scores") if r["route"] == "res8_pgd"}
    effects = {(r["method"], r["route"], r["reader"]): r for r in records("paired")
               if r["measure"] == "withdraw_shift_minus_withdraw_matched"}
    c = Canvas("17    /    只用于事后解释     ·     已知同一实例的干净原片     ·     PGD-20，8/255",
               "主方案的有效改动大多朝向原片，单独保留强响应区仍不够", (1800, 1050))
    c.d.rounded_rectangle((44, 170, 886, 847), 18, fill="white", outline=GRID, width=2)
    c.d.rounded_rectangle((908, 170, 1756, 847), 18, fill="white", outline=GRID, width=2)
    c.text((76, 222), "哪些改动让 R 判对？", 28, bold=True)
    c.text((76, 270), "R 来源 2425 张原输入均判错，表中为改动后正确数", 22, SUB)
    for x, label, hue in ((550, "单主干", TEAL), (765, "共享 DDIM", PURPLE)):
        c.text((x, 333), label, 23, hue, "mm", True)
    conditions = [("full", "全图实际输出"), ("toward", "仅保留朝原片、未越界部分"), ("remainder", "仅保留反向和过量部分"),
                  ("only_near", "仅保留强区及邻域全部改动"), ("except_near", "仅保留其余区域全部改动")]
    for j, (key, label) in enumerate(conditions):
        y = 394+j*76+(j >= 3)*25
        if j == 0:
            c.d.rounded_rectangle((66, y-31, 860, y+31), 10, fill="#ecf7f5")
        if j == 3:
            c.d.line((75, y-53, 853, y-53), fill=GRID, width=2)
        c.text((82, y), label, 23, INK, bold=j == 0)
        for x, m, color in ((550, "integrated", TEAL), (765, "pair", PURPLE)):
            c.text((x, y), scores[m, "res"][key], 30, color, "mm", True)
    c.text((81, 799), "两部分分别读图，因分类非线性，正确数不能相加。", 21, SUB)
    c.text((940, 222), "同等能量下，撤掉强区附近的改动更伤识别吗？", 26, bold=True)
    c.text((940, 270), "主方案  ·  读图准确率的额外下降，百分点与配对 95% 区间", 21, SUB)
    x = lambda value: 1172+value*66
    for v in range(7):
        c.d.line((x(v), 324, x(v), 754), fill=GRID, width=2)
        c.text((x(v), 788), v, 21, SUB, "mm")
    sources = [("R 自身", "res8_pgd", "res"), ("M 自身", "mob8_pgd", "mob"),
               ("ViT 自身", "vit8_pgd", "vit"), ("Swin 自身", "swin8_pgd", "swin"),
               ("VGG 自身", "vgg8_pgd", "vgg"), ("四外部读 R 图", "pgd", "same_external"),
               ("四外部各读自身", "pgd", "own_external")]
    for i, (name, route, reader) in enumerate(sources):
        y = 356+i*59+(i >= 5)*14
        r = effects["integrated", route, reader]
        delta, a, b = [float(r[k]) for k in ("delta", "lo", "hi")]
        if i == 5:
            c.d.line((934, y-35, 1730, y-35), fill=GRID, width=2)
        hue = BLUE if i < 5 else AMBER
        c.text((943, y), name, 22, INK, bold=i >= 5)
        c.d.line((x(a), y, x(b), y), fill=hue, width=5)
        for t in (a, b):
            c.d.line((x(t), y-10, x(t), y+10), fill=hue, width=3)
        c.d.ellipse((x(delta)-8, y-8, x(delta)+8, y+8), fill=hue)
        c.text((1717, y), f"{delta:.2f}", 24, hue, "rm", True)
    c.text((46, 901), "强响应区由原片互补频带估计，向外扩五个像素后平均覆盖 9.87%。右图分别撤回朝原片的改动，选取不重叠的平移区并逐图匹配能量。", 21, SUB)
    c.text((46, 964), "正值表示撤回强区附近比撤回对照区后判对更少。原片、掩码及拆分结果只用于说明机制，实际恢复过程无法读取这些信息。", 22, SUB)
    save(c, "intervention")


if __name__ == "__main__":
    draw()
