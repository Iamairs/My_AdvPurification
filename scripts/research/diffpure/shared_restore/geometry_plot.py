"""Paired reductions in mean squared error before and after matching each edit's RMS."""
from plots import Canvas, INK, TEAL, SUB, GRID, BLUE, read, save


CONTRASTS = (
    (8, "integrated", "pixel", "主方案 对 图像与噪声"),
    (8, "shift_equivariant", "iso_low", "循环和平移 对 原低档"),
    (8, "amp_interval", "shift_equivariant", "增加越界惩罚"),
    (8, "amp_both", "shift_equivariant", "同时增加两项"),
    (4, "amp_interval", "shift_equivariant", "增加越界惩罚"),
    (4, "amp_both", "shift_equivariant", "同时增加两项"),
)


def figure():
    records = read("edit_geometry/paired")
    lookup = {(int(r["level"]), r["method"], r["baseline"], r["reader"], r["metric"]): r
              for r in records if r["attack"] == "pgd"}
    if len(lookup) != 264 or any(r["n"] != "2425" for r in records):
        raise ValueError("Incomplete paired error contrasts")
    c = Canvas("MSTAR SOC     /     PGD-20     ·     逐张原片配对     ·     每路 2425 张",
               "把改动调到同样大小，恢复的优势还剩多少？", (1840, 1110))
    c.text((46, 169), "横轴为相对对照少了多少灰度均方误差，向右更好。短线为按原片配对的 95% 区间。", 23, SUB)
    for i, (name, color) in enumerate((("实际输出", BLUE), ("逐图缩到相同 RMS", TEAL))):
        x = 1198+220*i
        c.d.ellipse((x-8, 161, x+8, 177), fill=color)
        c.text((x+22, 169), name, 23, color, bold=True)
    for col, (reader, title) in enumerate((("res", "R 自身"), ("external", "四个外部模型各自来源的平均"))):
        left = 424+685*col
        c.d.rounded_rectangle((left, 221, left+662, 941), 14, fill="white", outline=GRID, width=2)
        c.text((left+24, 268), title, 26, INK, bold=True)
        for tick in range(-6, 7, 2):
            x = left+246+tick*34
            c.d.line((x, 344, x, 920), fill=SUB if tick == 0 else GRID, width=2)
            c.text((x, 315), str(tick), 19, SUB, "mm")
        c.text((left+558, 315), "差值", 20, SUB, "mm")
        for j, (level, a, b, desc) in enumerate(CONTRASTS):
            y = 390+96*j
            if col == 0:
                c.text((46, y-15), desc, 24, INK, bold=True)
                c.text((46, y+21), str(level)+"/255", 21, SUB)
            if j:
                c.d.line((left+18, y-48, left+645, y-48), fill=GRID, width=1)
            for k, (metric, color) in enumerate((("net", BLUE), ("shorter_gain", TEAL))):
                r = lookup[level, a, b, reader, metric]
                lo, mean, hi = [float(r[key]) for key in ("lo", "delta", "hi")]
                if not -6.5 <= lo <= mean <= hi <= 6.5:
                    raise ValueError("Check error axis")
                l, m, h = [left+246+34*t for t in (lo, mean, hi)]
                cy = y-18+36*k
                c.d.line((l, cy, h, cy), fill=color, width=4)
                c.d.ellipse((m-6, cy-6, m+6, cy+6), fill=color)
                c.text((left+559, cy), f"{mean:+.3f}", 23, color, "mm", True)
    c.text((46, 993), "后四行均以循环边界与平移训练为对照。两项指训练时改变输入偏差强度，以及惩罚反方向或超过原片的改动。", 22, SUB)
    c.text((46, 1045), "等长比较沿用各自改动方向，只在每张图上缩短较长的一方。用干净原片离线计算，衡量像素误差，不能推出判别是否恢复。", 22, SUB)
    save(c, "geometry")


if __name__ == "__main__":
    figure()
