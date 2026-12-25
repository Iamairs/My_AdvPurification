"""Visualize q/t interventions and normalized feature shifts on archived results."""
from mechanism_plot import Canvas, AMBER, BLUE, GRID, INK, SUB, TEAL, rows


def main():
    c = Canvas("07    /    MSTAR SOC     ·     仅一次去噪     ·     同一冻结模型与相同读出方法",
               "让网络按更强的噪声去噪，能否得到更稳定的分类信息？", (1860, 1000))
    c.text((45, 170), "q 控制实际注入的噪声，t 控制去噪器的时间条件。q = t 为标准首步预测。每个组合均用干净训练组重新拟合读出。", 23, SUB)
    for x in (45, 950):
        c.d.rounded_rectangle((x, 223, x+860, 860), radius=20, fill="white", outline=GRID, width=2)
    c.text((78, 273), "A     开发集判对数   /   413 张", 29, INK, bold=True)
    c.text((80, 331), "橙色为固定 PGD，灰色为干净图。方框标出匹配的档位。", 22, SUB)
    table = {(int(r["actual"]), int(r["condition"]), r["route"]): int(r["correct"]) for r in rows("noise_matrix_val")}
    c.text((90, 406), "t   /   q", 23, SUB)
    for i, t in enumerate((100, 180, 260)):
        y = 493+125*i
        c.text((119, y), t, 25, INK, "mm", True)
        for j, q in enumerate((0, 100, 180, 260)):
            x = 263+175*j
            if not i:
                c.text((x, 406), q, 25, INK, "mm", True)
            color = "#dff3ea" if (q, t) in ((100, 180), (180, 260)) else "#f2f6f9"
            c.d.rounded_rectangle((x-78, y-52, x+78, y+52), 12, fill=color,
                                  outline=BLUE if q == t else color, width=3)
            c.text((x, y-17), table[q, t, "pgd"], 33, AMBER, "mm", True)
            c.text((x, y+23), table[q, t, "clean"], 23, SUB, "mm")
    c.text((980, 273), "B     测试集各层的相对受扰偏移", 29, INK, bold=True)
    c.text((982, 331), "固定 PGD，2425 张。越小表示受扰前后越接近。", 22, SUB)
    data = {(int(r["actual"]), int(r["condition"]), r["stage"]): float(r["relative"])
            for r in rows("condition_geometry") if r["route"] == "pgd"}
    conditions = ((180, 180, AMBER), (220, 220, BLUE), (100, 180, TEAL))
    for j, (q, t, color) in enumerate(conditions):
        x = 988+j*237
        c.d.line((x, 404, x+39, 404), fill=color, width=6)
        c.text((x+53, 404), f"{q}/{t}", 23, color, bold=True)
    x0, width, bottom, height = 1070, 658, 753, 278
    for level in (0, .025, .05, .075, .1):
        y = bottom-height*level/.1
        c.d.line((x0, y, x0+width, y), fill=GRID, width=2)
        c.text((x0-20, y), f"{level:.3f}", 19, SUB, "rm")
    for j, (stage, caption) in enumerate(zip(("layer1", "layer2", "layer3", "layer4", "prediction"),
                                               ("第一层", "第二层", "第三层", "第四层", "预测向量"))):
        cx = x0+width*(j+.5)/5
        for k, (q, t, color) in enumerate(conditions):
            y = bottom-height*data[q, t, stage]/.1
            x = cx+(k-1)*32
            c.d.rectangle((x-13, y, x+13, bottom), fill=color)
        c.text((cx, 797), caption, 21, SUB, "mm")
    c.text((46, 917), "特征偏移为成对平方距离均值除以对应干净特征的总方差。各层通道统计先按训练分布标准化，预测向量为 512 维。", 22, SUB)
    c.text((46, 958), "绿色底色标出两组补充对照。100/180 在测试集固定 PGD 上的图像重建误差增大，但特征偏移减小，判对率由 77.94% 提高到 89.65%。", 22, SUB)
    c.save("conditioning")


if __name__ == "__main__":
    main()
