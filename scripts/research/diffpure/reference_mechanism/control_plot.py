"""Plot ordinary and original paired changes from the scored validation trajectories."""
from mechanism_plot import Canvas, rows, AMBER, BLUE, TEAL, SUB


def main():
    data = rows("trajectory_control")
    steps = list(range(1, 21))
    axis = ("反向预测序号", steps, [1, 5, 10, 15, 20])
    def lines(metric):
        output = []
        for rt, title, color in (("pgd", "原始 PGD", AMBER), ("roll", "随机环移", BLUE),
                                 ("sign", "随机符号", TEAL)):
            subset = [r for r in data if r["route"] == rt]
            assert [int(r["step"]) for r in subset] == steps and all(int(r["n"]) == 413 for r in subset)
            output.append((title, color, [float(r[metric]) for r in subset]))
        return output

    c = Canvas("MSTAR SOC     /     开发集 413 对     ·     180 档 DDIM-20     ·     每步单独拟合读出",
               "相近的图像差异，可能伴随完全不同的分类变化")
    c.graph(0, "A     配对预测图差异（灰度 RMS）", *axis, [0, .6, 1.2, 1.8, 2.4, 3],
            lines("image_rms"), "原始与环移两组末步相差仅 0.06 灰度。")
    c.graph(1, "B     判对数（共 413 张）", *axis, [300, 320, 340, 360, 380, 400, 420],
            lines("correct"), "末步与首步相比，原始少对 44 张，两项对照各少对 2 张。")
    c.text((46, 850), "三组的实际输入差异均约 7 灰度。环移只作用于输入差分，保留其空间形状，但改变它与原图的对应关系。", 23, SUB)
    c.save("trajectory_control")


if __name__ == "__main__":
    main()
