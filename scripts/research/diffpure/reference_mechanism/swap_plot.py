"""Visualize dependence on the source, observation network, teacher and noise level."""
from mechanism_plot import Canvas, INK, GRID, AMBER, TEAL, SUB, BLUE, rows

ROUTES = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack", "res4_pgd", "res4_autoattack")


def main():
    c = Canvas("06    /    MSTAR SOC     ·     2425 张图     ·     各组单独拟合相同的核岭回归",
               "换网络后首步预测仍有效，两档噪声的优劣随输入变化", (1810, 960))
    c.text((46, 163), "每列对应一个特征提取网络和一个预测目标。R 为 ResNet-18，M 为 MobileNet-v1。数值为十分类准确率 (%)。", 23, SUB)
    c.d.rounded_rectangle((45, 217, 1765, 867), radius=16, fill="white", outline=GRID, width=2)
    values = {(int(r["level"]), r["route"], r["model"]): float(r["pct"]) for r in rows("swap_scores")}
    centers = [450+167*j for j in range(8)]
    labels = ("干净图", "ResNet   PGD  8/255", "ResNet   AA     8/255", "Mobile   PGD  8/255",
              "Mobile   AA     8/255", "ResNet   PGD  4/255", "ResNet   AA     4/255")
    for t, level in enumerate((180, 220)):
        cx = centers[t*4]+250
        color = BLUE if not t else TEAL
        c.text((cx, 262), f"{level} 档", 30, color, "mm", True)
        c.d.line((cx-320, 291, cx+320, 291), fill=color, width=3)
    c.text((78, 333), "固定输入", 24, INK, bold=True)
    for i, caption in enumerate(labels):
        cy = 405+i*66
        c.text((78, cy), caption, 24, INK)
        if i in (0, 2, 4):
            c.d.line((75, cy+33, 1730, cy+33), fill=GRID, width=2)
        for t, level in enumerate((180, 220)):
            for k, code in enumerate(("res_res", "res_mob", "mob_res", "mob_mob")):
                cx = centers[t*4+k]
                if not i:
                    title = ["R → R", "R → M", "M → R", "M → M"][k]
                    c.text((cx, 333), title, 25, INK, "mm", True)
                vals = [values[level, ROUTES[i], m+"_123"] for m in ("res_res", "res_mob", "mob_res", "mob_mob")]
                if vals[k] == max(vals):
                    c.d.rounded_rectangle((cx-58, cy-24, cx+58, cy+24), radius=8, fill="#dbf2ed")
                c.text((cx, cy), f"{vals[k]:.2f}", 26, TEAL if vals[k] == max(vals) else INK, "mm", vals[k] == max(vals))
    c.text((45, 910), "箭头前为首步图的特征来源，箭头后为干净训练图的分数来源。浅绿色标出各档每行最高值，不表示差异有统计显著性。", 22, SUB)
    c.save("swap")


if __name__ == "__main__":
    main()
