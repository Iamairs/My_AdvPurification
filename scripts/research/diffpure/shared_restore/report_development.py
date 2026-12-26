"""Visualize development tradeoffs, including the missing earlier mild controls after replay."""
from comparison_plot import bars
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


def signal():
    table = read("fidelity_comparison/development/scores")
    rows = []
    for mode, name in (("region", "区域保真"), ("soft", "末端分布"),
                       ("path", "双位置 · 高档"), ("self", "双位置 · 低档"),
                       ("off", "关闭反馈"), ("full", "更强分布约束"),
                       ("gentle", "更强区域保护"), ("unweighted", "无区域项")):
        values = {r["route"]: r for r in table if r["model"].split("_")[:2] == ["fidelity", mode]
                  and r["method"] == r["native"]}
        if len(values) != 3:
            raise ValueError("Incomplete panel")
        rows.append((name, values))
    c = Canvas("08    /    MSTAR SOC     ·     开发组每路 413 张     ·     相同初始权重和 3000 步更新",
               "按同一张图统计，识别改善和保真改善有时会分开")
    bars(c, 44, "A     当前权重读取自身来源", rows, "pgd", 413)
    bars(c, 916, "B     旧版权重读取自身来源", rows, "old", 413)
    c.text((46, 850), "双位置表示在 80% 与 100% 两个修正幅度上要求接近干净图的教师分布。此图只比较各组直接输出，未做额外分尺度放大。", 22, SUB)
    save(c, "fidelity")


def scatter():
    data = read("fidelity_comparison/development/ranking")
    if len(data) != 42:
        raise ValueError("Expect 14 models and 3 adjustments")
    c = Canvas("09    /    MSTAR SOC     ·     14 个继续训练模型 × 3 种输出幅度     ·     只用开发集",
               "同时满足纠错和结构改善的图像有多少")
    colors = {"direct": TEAL, "mild": BLUE, "medium": AMBER}
    for i, (name, title) in enumerate((("current", "A     当前来源"), ("previous", "B     旧来源"))):
        start = 44+872*i
        c.d.rounded_rectangle((start, 172, start+840, 797), 18, fill="white", outline=GRID, width=2)
        c.text((start+32, 215), title, 28, bold=True)
        for j, (key, label) in enumerate((("direct", "直接输出"), ("mild", "温和放大"), ("medium", "中等放大"))):
            x = start+85+232*j
            c.d.ellipse((x, 255, x+20, 275), fill=colors[key])
            c.text((x+30, 265), label, 22, SUB)
        base = start+90
        px = lambda n: base+690*n/420
        py = lambda n: 690-356*n/300
        for n in range(0, 401, 100):
            c.d.line((px(n), py(0), px(n), py(300)), fill=GRID, width=1)
            c.text((px(n), 710), n, 20, SUB, "mm")
        for n in range(0, 301, 50):
            c.d.line((px(0), py(n), px(420), py(n)), fill=GRID)
            c.text((base-12, py(n)), n, 20, SUB, "rm")
        c.text((base, 308), "纠错且五项保真改善  ↑", 20, SUB)
        c.text((base+340, 754), "判对数  →", 23, SUB, "mm")
        for j, row in enumerate(data):
            k = row["method"].partition("_")[2] or "direct"
            a, b = int(row[name+"_correct"]), int(row[name+"_five"])
            x, y = px(a), py(b)
            c.d.ellipse((x-6, y-6, x+6, y+6), fill=colors[k], outline="white")
        for j, item in enumerate((data[0], max((r for r in data if r["recognition_ok"] == "True"),
                                                key=lambda r: int(r["worst_correct"])))):
            x, y = px(int(item[name+"_correct"])), py(int(item[name+"_five"]))
            c.d.ellipse((x-11, y-11, x+11, y+11), outline=INK if not j else PURPLE, width=3)
    c.text((46, 850), "深色圈为联合改善优先，紫圈为识别优先。每个点对应同一份模型与一种输出设置，筛选时先比较两列中较小的张数。", 22, SUB)
    save(c, "selection")


if __name__ == "__main__":
    signal()
    scatter()
