"""Compare the direct and image outputs using the same single-image benchmark."""
import math

from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, BLUE, rows

METHODS = (
    ("direct", "一次观测，直接分类", "single"),
    ("antithetic", "正反观测，直接分类", "pair2"),
    ("input", "一次观测，原图校正", "raw_15"),
    ("ddim", "无引导 DDIM", "ddim"),
    ("guided", "后十步引导 B3", "generated"),
    ("endpoint", "一次观测，末图校正", "single"),
    ("pair_endpoint", "正反观测，末图校正", "pair2"),
)


def main():
    timings = {r["method"]: r for r in rows("pair_endpoints/timing") if r["batch"] == "1"}
    rates = {(folder, r["method"], r["reader"], r["route"]): 100*int(r["correct"])/int(r["n"])
             for folder in ("local_full", "pair_endpoints")
             for r in rows(folder+"/scores") if r["split"] == "full"}
    c = Canvas("14    /    MSTAR SOC     ·     2,425 张     ·     100/180 第四层 MLP     ·     固定输入",
               "只要类别，还是需要一张能交给其他分类器的图？", (1910, 1150))
    c.d.rounded_rectangle((46, 175, 1864, 927), 19, fill="white", outline=GRID, width=2)
    c.text((85, 226), "处理方式", 27, bold=True)
    c.text((430, 225), "前向次数", 23, INK, "mm", True)
    for left, color, label in ((536, BLUE, "ResNet-18   ·   正确率 %"), (946, TEAL, "MobileNet   ·   正确率 %")):
        c.text((left+175, 225), label, 25, color, "mm", True)
        for k, s in enumerate(("干净", "PGD-20", "AA")):
            c.text((left+50+125*k, 278), s, 21, SUB, "mm")
    c.text((1564, 224), "单图耗时中位数  (ms)", 25, INK, "mm", True)
    a, b = 1360, 1710
    tick_step = max(1, math.ceil(max(float(r["median_ms"]) for r in timings.values())/150))*50
    ticks = range(0, 4*tick_step, tick_step)
    px = lambda t: a+(b-a)*t/ticks[-1]
    for tick in ticks:
        c.text((px(tick), 278), tick, 20, SUB, "mm")
    for i, (name, label, method) in enumerate(METHODS):
        y = 349+86*i
        row = timings[name]
        direct = i < 2
        if i in (1, 6):
            c.d.rounded_rectangle((66, y-38, 1844, y+38), 10, fill="#ecf4fd" if direct else "#e2f5ee")
        if i in (0, 2):
            c.d.line((70, y-43, 1840, y-43), fill=GRID, width=2)
        c.text((85, y), label, 24, INK, bold=i in (1, 6))
        c.text((430, y), row["nfe"], 25, INK, "mm")
        folder = "pair_endpoints" if method in ("single", "pair2") else "local_full"
        for left, reader, source, color in ((536, "resnet", "res8", BLUE), (946, "mobile", "mob8", TEAL)):
            for k, route in enumerate(("clean", source+"_pgd", source+"_autoattack")):
                x = left+50+125*k
                if direct and reader == "mobile":
                    c.text((x, y), "—", 22, SUB, "mm")
                    continue
                value = rates[folder, method, "reference" if direct else reader, route]
                c.text((x, y), f"{value:.2f}", 25, color, "mm", i in (1, 6))
        for tick in ticks:
            c.d.line((px(tick), y-35, px(tick), y+35), fill=GRID, width=2)
        elapsed = float(row["median_ms"])
        if not 0 <= elapsed <= ticks[-1]:
            raise ValueError("Check time axis bounds")
        c.d.rounded_rectangle((a, y-11, px(elapsed), y+11), 4, fill=BLUE if direct else TEAL)
        c.text((1820, y), f"{elapsed:.2f}", 23, INK, "rm", True)
    c.text((52, 982), "每列受扰图均针对该列的原始分类器生成。只有 ResNet-18 参与参考和引导。直接分类没有图像可供 MobileNet 复用。", 23, INK)
    c.text((52, 1040), "前向次数只计去噪器。正反观测共享权重，末图方案只跑一次 DDIM-20。共享 RTX 4090 上交错测试 14 轮，包含最终分类。", 23, SUB)
    c.text((52, 1097), "受扰输入沿用存档，预算 8/255。未针对完整防御重新生成。干净图原始正确率为 ResNet-18 的 98.52% 和 MobileNet 的 98.23%。", 23, SUB)
    c.save("output_cost")


if __name__ == "__main__":
    main()
