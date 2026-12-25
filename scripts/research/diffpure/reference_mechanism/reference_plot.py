"""Show where a clean reference is fitted and how the two output paths use it."""
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, BLUE, PURPLE, AMBER, rows


def arrow(c, chain, color=SUB, size=6):
    c.d.line(chain, fill=color, width=size, joint="curve")
    x, y = chain[-1]
    u, v = chain[-2]
    dx = (x > u)-(x < u)
    dy = (y > v)-(y < v)
    if abs(dx)+abs(dy) != 1:
        raise ValueError("Use a horizontal or vertical endpoint")
    c.d.polygon([(x, y), (x-17*dx+10*dy, y-17*dy+10*dx),
                 (x-17*dx-10*dy, y-17*dy-10*dx)], fill=color)


def box(c, pos, title, labels, color, background="white"):
    a, b, d, e = pos
    cx, cy = (a+d)/2, (b+e)/2
    c.d.rounded_rectangle(pos, 18, fill=background, outline=color, width=3)
    c.text((cx, cy-22*len(labels)), title, 28, color, "mm", True)
    for i, t in enumerate(labels):
        c.text((cx, cy-22*len(labels)+46+38*i), t, 22, INK, "mm")


def main():
    sigma = {int(r["level"]): float(r["equivalent_sigma"]) for r in rows("strengths")}
    c = Canvas("方法概览    /    MSTAR SOC     ·     128 × 128 单通道     ·     同一冻结 ResNet-18",
               "先预测干净语义，再按任务选择分类或输出图像", (1970, 1440))
    c.d.rounded_rectangle((45, 171, 1925, 550), 22, fill="white", outline=GRID, width=2)
    c.text((80, 219), "训练读出    /    只用 2,334 张干净训练图", 30, bold=True)
    box(c, (83, 320, 340, 458), "干净图", ("同一张图配对",), BLUE)
    box(c, (443, 267, 1018, 382), "100/180 单次观测", ("第四层均值与标准差，1,024 维",), TEAL, "#edfaf6")
    box(c, (1115, 267, 1487, 382), "普通 MLP", ("预测 512 维向量",), PURPLE, "#f5f2fb")
    box(c, (443, 410, 1487, 515), "原图经过冻结的分类器", ("第四层全局平均池化，得到 512 维训练目标",), BLUE)
    box(c, (1607, 308, 1885, 472), "均方误差", ("只更新 MLP", "两个基础网络冻结"), PURPLE, "#f5f2fb")
    arrow(c, [(340, 388), (389, 388), (389, 325), (441, 325)])
    arrow(c, [(389, 388), (389, 462), (441, 462)])
    arrow(c, [(1018, 325), (1113, 325)])
    arrow(c, [(1487, 325), (1546, 325), (1546, 348), (1605, 348)])
    arrow(c, [(1487, 462), (1546, 462), (1546, 435), (1605, 435)])
    c.d.rounded_rectangle((45, 583, 1925, 1320), 22, fill="white", outline=GRID, width=2)
    c.text((80, 635), "推理    /    只需要当前图像和随机噪声", 30, bold=True)
    box(c, (83, 849, 334, 1011), "待处理图", ("输入范围 [0, 1]", "无需位置或方位"), BLUE)
    box(c, (420, 703, 923, 922), "首步观测    100/180",
        (f"实际加噪 σ = {sigma[100]:.2f} 灰度", "去噪器按 180 档预测噪声",
         f"按 σ = {sigma[180]:.2f} 灰度扣除"), TEAL, "#edfaf6")
    box(c, (1004, 703, 1431, 922), "固定语义参考",
        ("第四层统计 → 已训练的 MLP", "一次得到一份 512 维向量", "正反两次时取向量均值"), PURPLE, "#f5f2fb")
    box(c, (1516, 703, 1887, 922), "A    直接输出类别",
        ("原线性分类头判读", "共 1 或 2 次去噪器前向", "无需反向生成"), BLUE, "#eff6fc")
    box(c, (420, 1031, 923, 1218), "原生 DDIM-20",
        ("以第一份噪声从 180 档开始", "无引导反向生成一次末图"), TEAL, "#edfaf6")
    box(c, (1004, 1031, 1431, 1218), "末图局部校正",
        ("向固定参考靠近", "更新 10 次，步幅 0.6"), AMBER, "#fff5ed")
    box(c, (1516, 1031, 1887, 1218), "B    输出校正图",
        ("交给原模型或其他分类器", "共 21 或 22 次去噪器前向"), BLUE, "#eff6fc")
    arrow(c, [(334, 926), (375, 926), (375, 814), (418, 814)])
    arrow(c, [(375, 926), (375, 1126), (418, 1126)])
    for a, b in ((923, 1002), (1431, 1514)):
        for y in (814, 1126):
            arrow(c, [(a, y), (b, y)])
    arrow(c, [(1217, 922), (1217, 1029)], PURPLE)
    c.text((1245, 975), "只在末图使用", 22, PURPLE)
    c.text((80, 1273), "正反观测对同一张图使用 ε 和 −ε。两份观测共享模型权重，图像分支只用 ε 完成一次无引导 DDIM。", 24, SUB)
    c.text((50, 1381), "100、180 表示噪声档位。20 表示反向去噪次数。10 次局部校正使用冻结分类器的梯度，不再调用去噪器。", 26, INK)
    c.save("reference_method")


if __name__ == "__main__":
    main()
