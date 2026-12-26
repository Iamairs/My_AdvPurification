"""Plot all four test positions, keeping absolute performance and consistency separate."""
from plots import Canvas, INK, TEAL, SUB, GRID, BLUE, read, save


CONDITIONS = (("iso_low", "原低档", BLUE), ("shift_equivariant", "循环与平移", TEAL))
ROUTES = (("clean", "干净图 · R"), ("res8_pgd", "R 来源 · R 读图"), ("mob8_pgd", "M 来源 · M 读图"))
OFFSETS = ((0, 0), (3, -5), (16, -16), (-29, 21))


def figure():
    scores = {(r["route"], r["method"], int(r["dy"]), int(r["dx"])): r
              for r in read("translation_eval/test/scores")}
    all_pos = {(r["route"], r["method"]): r for r in read("translation_eval/test/all_positions")}
    if len(scores) != 24 or len(all_pos) != 6 or any(r["n"] != "2425" for r in scores.values()):
        raise ValueError("Incomplete positions")
    c = Canvas("MSTAR SOC     /     位置复核     ·     固定 8/255 输入     ·     每路 2425 张",
               "换个位置，哪些图仍然能被原来的分类器认出？", (1830, 1100))
    c.text((46, 170), "上排数字为判对张数，水平条均按 2425 张绘制。下排为逆移输出与原坐标输出的差异 RMS，单位为灰度级。", 23, SUB)
    columns = [480, 708, 936, 1164, 1400, 1640]
    for j, title in enumerate(("原坐标", "(3, −5)", "(16, −16)", "(−29, 21)", "四次均对", "均对且保真")):
        c.text((columns[j], 236), title, 24, INK, "mm", True)
    for i, (rt, title) in enumerate(ROUTES):
        y = 266+236*i
        c.d.rounded_rectangle((36, y, 1794, y+222), 15, fill="white", outline=GRID, width=2)
        c.text((66, y+36), title, 23, INK, "lm", True)
        c.d.line((1280, y+22, 1280, y+200), fill=GRID, width=2)
        for k, (method, name, color) in enumerate(CONDITIONS):
            cy = y+57+94*k
            v = all_pos[rt, method]
            c.text((66, cy+23), name, 23, color, "lm", True)
            for j, cx in enumerate(columns):
                if j < 4:
                    rec = scores[(rt, method, *OFFSETS[j])]
                    hits, rms = int(rec["correct"]), float(rec["rms"])
                    if j == 0 and hits != int(v["correct"]):
                        raise ValueError("Different origin")
                    bottom = f"{rms:.4f}" if rms and rms < .01 else f"{rms:.2f}"
                else:
                    if rt == "clean" and j == 5:
                        c.text((cx, cy+14), "—", 26, SUB, "mm")
                        continue
                    hits = int(v["all_correct" if j == 4 else "all_joint"])
                    bottom = "逐图取交集" if j == 4 else "已受损 " + v["damaged"]
                c.d.rounded_rectangle((cx-90, cy+6, cx+16, cy+17), 5, fill="#ecf1f5")
                if hits:
                    c.d.rectangle((cx-90, cy+6, cx-90+106*hits/2425, cy+17), fill=color)
                c.text((cx+95, cy+11), hits, 25, color, "rm", True)
                c.text((cx, cy+47), bottom, 19, SUB, "mm")
    c.text((48, 1012), "R 是 ResNet-18，M 是 MobileNet-v1。受扰输入均为 PGD-20。循环位移作用于净化器，分类器始终读取逆移后的图像。", 22, SUB)
    c.text((48, 1058), "最后一列要求原片正确、受扰后错误，再在四个位置均判回且五项保真都改善。这里没有追加特征更近的条件。", 22, SUB)
    save(c, "position")


if __name__ == "__main__":
    figure()
