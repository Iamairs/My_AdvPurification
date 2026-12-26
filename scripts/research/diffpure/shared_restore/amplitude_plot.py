"""How often was the reader corrected at the cost of greater error to the original?"""
from plots import Canvas, INK, TEAL, SUB, GRID, BLUE, AMBER, read, save


METHODS = (("shift_equivariant", "循环与平移"), ("amp_mixed", "加变强度"),
           ("amp_interval", "加越界惩罚"), ("amp_both", "两项都加"))


def figure():
    scores = {(int(r["level"]), r["attack"], r["method"]): r for r in read("amplitude_comparison/overview")}
    if len(scores) != 16 or any(int(r["n"]) != 2425 for r in scores.values()):
        raise ValueError("Incomplete amplitude evaluation")
    c = Canvas("MSTAR SOC     /     两档真实缓存     ·     固定 R 来源     ·     每组 2425 张原片",
               "重新判对的图里，多少张也更接近原片？", (1840, 1150))
    c.text((46, 171), "每条只统计 R 在原片正确、受扰时出错、恢复后重新判对的图。横条等长表示相同张数，右侧直接列出精确计数。", 23, SUB)
    for i, (name, color) in enumerate((("五项均改善", TEAL), ("其余纠正", "#a9bed1"), ("全图 RMSE 反而升高", AMBER))):
        x = 48+285*i
        c.d.rounded_rectangle((x, 212, x+34, 229), 3, fill=color)
        c.text((x+44, 219), name, 22, SUB)
    for row, (attack, label) in enumerate((("pgd", "PGD-20"), ("autoattack", "AutoAttack"))):
        for col, level in enumerate((4, 8)):
            left, top = 36+894*col, 268+386*row
            c.d.rounded_rectangle((left, top, left+870, top+364), 14, fill="white", outline=GRID, width=2)
            v = scores[level, attack, METHODS[0][0]]
            c.text((left+30, top+43), f"{level}/255     ·     {label}", 28, INK, bold=True)
            c.text((left+832, top+43), f'原本受损 {v["r_damaged"]} 张', 21, SUB, "rm")
            for j, k in enumerate(("纠正", "五项", "误差升高")):
                c.text((left+608+j*89, top+101), k, 19, (INK, TEAL, AMBER)[j], "mm", True)
            c.text((left+170, top+101), "0", 18, SUB)
            c.text((left+545, top+101), "1200 张", 18, SUB, "rm")
            for k, (method, desc) in enumerate(METHODS):
                r = scores[level, attack, method]
                y = top+150+56*k
                n, good, bad = map(int, (r["r_repaired"], r["r_joint"], r["r_worse"]))
                if not 0 <= good+bad <= n <= 1200 or v["r_damaged"] != r["r_damaged"]:
                    raise ValueError("Unmatched recovery counts")
                c.text((left+26, y), desc, 22, INK, bold=k == 0)
                x = left+170
                c.d.rectangle((x, y-10, x+375, y+10), fill="#edf2f6")
                for count, color in ((good, TEAL), (n-good-bad, "#a9bed1"), (bad, AMBER)):
                    if count:
                        end = x+count*375/1200
                        c.d.rectangle((x, y-10, end, y+10), fill=color)
                        x = end
                for j, count in enumerate((n, good, bad)):
                    c.text((left+608+j*89, y), count, 23, (INK, TEAL, AMBER)[j], "mm", True)
    c.text((46, 1060), "五项包括全图 RMSE、SSIM、强响应区误差、附近弱响应区误差和局部对比误差。其余纠正指 RMSE 未增加但五项未全部改善。", 22, SUB)
    c.text((46, 1106), "不同方法救回的图不完全相同。4/255 的 PGD 中，循环与平移、两项都加共同救回 280 张，其中误差上升分别有 265 和 198 张。", 22, SUB)
    save(c, "amplitude")


if __name__ == "__main__":
    figure()
