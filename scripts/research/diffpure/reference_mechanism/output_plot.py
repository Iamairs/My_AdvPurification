"""Plot decisions and measurements for each way of using the same single observation."""
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, BLUE, PURPLE, rows

ORDER = ("raw", "raw_15", "ddim", "generated", "end_06")
NAMES = ("未处理输入", "原图校正", "无引导 DDIM", "后十步引导", "末图再校正")


def main():
    data = {(r["route"], r["reader"], r["method"]): float(r["pct"])
            for r in rows("local_full/scores") if r["split"] == "full"}
    stats = {(r["route"], r["method"]): r for r in rows("local_full/fidelity") if r["split"] == "full"}
    c = Canvas("13    /    MSTAR SOC     ·     2,425 张     ·     固定 PGD-20 输入     ·     判对比例（%）",
               "换一台分类器读图，哪种校正仍然有效？", (1800, 1000))
    for j, (route, name) in enumerate((("res8_pgd", "针对 ResNet-18 生成的输入"),
                                       ("mob8_pgd", "针对 MobileNet 生成的输入"))):
        x = 44+872*j
        c.d.rounded_rectangle((x, 168, x+840, 852), 18, fill="white", outline=GRID, width=2)
        c.text((x+30, 218), name, 30, bold=True)
        for k, (label, color) in enumerate((("R 判图", BLUE), ("M 判图", TEAL))):
            a = x+34+142*k
            c.d.rounded_rectangle((a, 267, a+28, 284), 4, fill=color)
            c.text((a+38, 275), label, 22, color, bold=True)
        direct = data[route, "resnet", "reference"]
        c.text((x+370, 275), f"R 直接读参考   {direct:.2f}%", 22, PURPLE, bold=True)
        start = x+204
        for tick in range(0, 101, 25):
            px = start+4.4*tick
            c.text((px, 342), tick, 20, SUB, "mm")
            c.d.line((px, 367, px, 791), fill=GRID, width=2)
        c.text((x+763, 342), "SSIM", 22, INK, "mm", True)
        for i, method in enumerate(ORDER):
            y = 410+84*i
            c.text((x+179, y), NAMES[i], 22, INK, "rm")
            for reader, dy, color in (("resnet", -15, BLUE), ("mobile", 15, TEAL)):
                value = data[route, reader, method]
                end = start+value*4.4
                if value:
                    c.d.rounded_rectangle((start, y+dy-11, end, y+dy+11), 4, fill=color)
                c.text((end+9, y+dy), f"{value:.2f}", 19, color, bold=True)
            ssim = float(stats[route, method]["ssim"])
            c.text((x+763, y), f"{ssim:.3f}", 22, INK, "mm", True)
        c.text((x+30, 816), "下游使用原始冻结模型。SSIM 以未处理的对应干净图为参照。", 21, SUB)
    c.text((48, 906), "R 为 ResNet-18，M 为 MobileNet。参考与局部校正只用 R。两组输入来自同一批目标，分别针对不同的原始分类器。", 23, SUB)
    c.text((48, 955), "原图校正每次 1.5 灰度，反向后十步与末图校正每次 0.6 灰度，均做十次更新。各方法共用随机场，未对防御流程重新生成输入。", 23, SUB)
    c.save("output_paths")


if __name__ == "__main__":
    main()
