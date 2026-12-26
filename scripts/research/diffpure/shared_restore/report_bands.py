"""Visualize bandwise MSE changes of a fixed restoration model in the grayscale domain."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, read, save


NAMES = ("res", "mob", "vit", "swin", "vgg")
LABELS = ("ResNet", "MobileNet", "ViT", "Swin", "VGG")
BINS = ((0, 1), (1, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 200), (0, 200))


def cell(value):
    rgb = (187, 225, 216) if value >= 0 else (252, 206, 181)
    weight = min(abs(value)/2.0, 1.)**.5
    return tuple(round(249+(v-249)*weight) for v in rgb)


def draw():
    table = read("bands/primary/frequency")
    items = {(r["route"], int(r["low"]), int(r["high"])): r
             for r in table if r["method"] == "integrated"}
    c = Canvas("11    /    MSTAR SOC     ·     已固定的单主干模型     ·     各来源 2425 张",
               "相同的模型，在不同受扰来源上修复了哪些尺度", (1800, 1220))
    for j, (attack, label) in enumerate((("pgd", "A     PGD-20"), ("autoattack", "B     AutoAttack"))):
        top = 171+j*463
        c.d.rounded_rectangle((44, top, 1756, top+435), 18, fill="white", outline=GRID, width=2)
        c.text((76, top+42), label, 28, bold=True)
        for col, key in enumerate(("直流", "1–7", "8–15", "16–31", "32–63", "64–127", "≥128", "全频段", "方向余弦", "投影比例")):
            c.text((353+138*col, top+96), key, 22, SUB, "mm", True)
        for row, name in enumerate(NAMES):
            route = name+"8_"+attack
            y = top+148+59*row
            c.text((81, y), LABELS[row], 24, bold=True)
            data = [items[route, a, b] for a, b in BINS]
            if abs(sum(float(r["reduction"]) for r in data[:-1])-float(data[-1]["reduction"])) > 1e-8:
                raise ValueError("Non-additive frequency components")
            for col, r in enumerate(data):
                value = float(r["reduction"])
                x = 353+138*col
                c.d.rounded_rectangle((x-65, y-25, x+65, y+25), 6, fill=cell(value))
                c.text((x, y), f"{value:+.2f}", 23, TEAL if value >= 0 else AMBER, "mm", col == 7)
            for col, key in enumerate(("cosine", "removed")):
                c.text((353+(8+col)*138, y), f'{float(data[-1][key]):.3f}', 24, INK, "mm", True)
    c.text((47, 1114), "色块为输入误差减去输出误差，单位为灰度级平方。绿色表示误差下降，橙色表示上升。列为二维正交 DCT 径向索引。", 22, SUB)
    c.text((47, 1162), "最后两列比较实际改动与同图精确恢复方向。投影比例为两者内积除以精确恢复的能量，分母为组内总和。", 22, SUB)
    save(c, "bands")


if __name__ == "__main__":
    draw()
