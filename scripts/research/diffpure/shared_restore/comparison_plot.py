"""Plot development summaries without selecting the displayed examples from the test split."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


def bars(c, x, heading, rows, route, scale=400):
    c.d.rounded_rectangle((x, 172, x+840, 797), 18, fill="white", outline=GRID, width=2)
    c.text((x+32, 219), heading, 28, bold=True)
    for dx, text, col in ((34, "训练条件", SUB), (323, "判对", BLUE), (502, "判对且五项改善", TEAL)):
        if dx == 34:
            c.text((x+dx, 278), text, 21, col)
        else:
            c.d.rounded_rectangle((x+dx, 270, x+dx+32, 286), 4, fill=col)
            c.text((x+dx+41, 278), text, 22, col)
    h = min(74, 441//len(rows))
    for j, (name, pair) in enumerate(rows):
        y = 343+h*j
        p = pair[route]
        c.text((x+34, y), name, 23, INK, bold=j in (2, 3))
        for dy, key, color in ((-13, "correct", BLUE), (13, "fix_five", TEAL)):
            n = int(p[key])
            left = x+278
            right = left+465*n/scale
            c.d.rounded_rectangle((left, y+dy-7, left+465, y+dy+7), 3, fill="#edf2f6")
            if n:
                c.d.rounded_rectangle((left, y+dy-7, right, y+dy+7), 3, fill=color)
            c.text((right+10, y+dy), n, 20, color, bold=True)


def signal():
    table = read("fidelity_comparison/signal/scores")
    rows = []
    for mode, name in (("continue", "原损失继续训练"), ("strong", "增强单教师"),
                       ("two", "两教师 · 高档"), ("self", "两教师 · 自身"),
                       ("off", "两教师 · 关闭"), ("heavy", "更强双教师监督")):
        values = {r["route"]: r for r in table if r["model"].split("_")[1] == mode and r["method"] == r["native"]}
        rows.append((name, values))
    c = Canvas("07    /    MSTAR SOC     ·     开发组每路 413 张     ·     相同初始权重和 3000 步更新",
               "更强的特征监督提高识别率，同时满足图像保真的样本却变少")
    bars(c, 44, "A     当前权重读取自身来源", rows, "pgd")
    bars(c, 916, "B     旧版权重读取自身来源", rows, "old")
    c.text((46, 850), "五项指全图灰度误差、SSIM、强响应区误差、邻近弱响应区误差和局部亮暗关系。两组输入的原始判对数均为零。", 22, SUB)
    save(c, "signal")


if __name__ == "__main__":
    signal()
