"""Plot matched residuals and translation tests using the published per-condition tables."""
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, BLUE, AMBER, PURPLE, rows


def frame(c, left, title, caption):
    c.d.rounded_rectangle((left, 172, left+836, 814), 20, fill="white", outline=GRID, width=2)
    c.text((left+32, 222), title, 30, bold=True)
    c.text((left+32, 272), caption, 22, SUB)


def axis(c, left):
    for k in range(0, 101, 25):
        x = left+241+4.4*k
        c.text((x, 333), k, 19, SUB, "mm")
        c.d.line((x, 359, x, 756), fill=GRID, width=2)


def main():
    c = Canvas("11    /    MSTAR SOC 与 EOC-2 VV     ·     固定 PGD-20 输入     ·     判对比例（%）",
               "相同幅度下残差方向很重要，平移训练的收益也取决于输入", (1800, 995))
    frame(c, 44, "额外扣除哪一种残差？", "固定实际强度与网络时间为 100。前三层核岭，2,425 张。")
    frame(c, 920, "平移增广能否同时改善不同输入？", "100/180 第四层 MLP。每图四次训练观测，三种子均值。")
    axis(c, 44)
    axis(c, 920)
    baseline = {r["method"]: r for r in rows("residual_controls") if r["route"] == "pgd"}
    order = [("base", "无额外扣除"), ("opposite", "反向加回"), ("actual_noise", "已知注入噪声"),
             ("fresh_noise", "独立随机噪声"), ("shifted", "环移预测残差"), ("extrapolated", "原位预测残差")]
    c.text((799, 333), "RMSE", 20, SUB, "mm")
    for j, (name, label) in enumerate(order):
        y = 389+66*j
        color = TEAL if name == "extrapolated" else AMBER if name == "opposite" else BLUE
        value = float(baseline[name]["pct"])
        c.text((256, y), label, 23, INK, "rm")
        end = 285+4.4*value
        c.d.rounded_rectangle((285, y-15, end, y+15), 6, fill=color)
        c.text((end+9, y), f"{value:.1f}", 20, color, bold=True)
        c.text((799, y), f"{float(baseline[name]['rmse']):.2f}", 21, SUB, "mm")
    data = {(r["domain"], r["mode"]): float(r["mean"]) for r in rows("shift_summary")
            if r["layers"] == "4" and r["route"] in ("pgd", "res8_pgd")}
    names = [("soc", "原位 SOC"), ("seen", "先前八个位移"), ("new", "新增四个位移"),
             ("BMP2", "异车 BMP2"), ("T72", "异车 T72")]
    c.text((1678, 333), "差值", 20, SUB, "mm")
    for j, (d, label) in enumerate(names):
        y = 391+83*j
        c.text((1134, y), label, 23, INK, "rm")
        delta = data[d, "shift"]-data[d, "fixed"]
        for mode, color, dy in (("fixed", PURPLE, -14), ("shift", TEAL, 14)):
            value = data[d, mode]
            end = 1161+4.4*value
            c.d.rounded_rectangle((1161, y+dy-10, end, y+dy+10), 4, fill=color)
            c.text((end+8, y+dy), f"{value:.1f}", 19, color, bold=True)
        c.text((1678, y), f"{delta:+.1f}", 21, TEAL if delta > 0 else AMBER, "mm", True)
    c.text((76, 779), "RMSE 以灰度计，越小表示越接近原始干净图。", 21, SUB)
    c.text((950, 779), "上条为四次原位训练", 21, PURPLE, bold=True)
    c.text((1220, 779), "下条为一次原位加三次随机平移", 21, TEAL, bold=True)
    c.text((48, 871), "左图后五组逐张匹配裁剪前额外改动的均方根。原位预测残差和独立随机噪声的重建误差相近，判对比例相差约 20.5 个百分点。", 23, SUB)
    c.text((48, 930), "右图的位移复用同一批 200 张图，先按原图平均。异车 BMP2、T72 分别为 857、2,712 张，仍按原十个类别判断。", 23, SUB)
    c.save("evidence")


if __name__ == "__main__":
    main()
