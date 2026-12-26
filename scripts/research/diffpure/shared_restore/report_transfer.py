"""Visualize frozen source-reader interactions and the within-instance margin comparison."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, read, save


MODELS = ("res", "mob", "vit", "swin", "vgg")
TITLES = ("ResNet", "Mobile", "ViT", "Swin", "VGG")


def tone(q):
    low, high = (242, 247, 249), (0, 115, 109)
    return tuple(round((1-q)*a+q*b) for a, b in zip(low, high))


def plot(attack, name):
    c = Canvas(f"15    /    MSTAR SOC     ·     固定 {name}，8/255     ·     每路 2425 张",
               "换了输入来源，同一分类器的纠错能力差别很大", (1800, 1370))
    data = {(r["source"], r["reader"], r["method"]): int(r["correct"])/int(r["n"])
            for r in read("source_gap/matrix") if r["attack"] == attack}
    for panel, (method, desc) in enumerate((("raw", "A     原始受扰图"), ("integrated", "B     单主干恢复图"))):
        x = 44+panel*872
        c.d.rounded_rectangle((x, 165, x+840, 704), 18, fill="white", outline=GRID, width=2)
        c.text((x+30, 211), desc, 28, bold=True)
        c.text((x+810, 211), "列为读图分类器，数值为准确率 (%)", 21, SUB, "rm")
        c.text((x+32, 277), "输入来源", 22, SUB)
        for i, label in enumerate(TITLES):
            c.text((x+214+132*i, 277), label, 22, INK, "mm", True)
            c.text((x+32, 349+i*70), label, 22, INK, bold=True)
        for j, src in enumerate(MODELS):
            for i, reader in enumerate(MODELS):
                mid, y = x+214+132*i, 349+j*70
                value = data[src, reader, method]
                c.d.rounded_rectangle((mid-62, y-31, mid+62, y+31), 5, fill=tone(value),
                                      outline=AMBER if i == j else None, width=4)
                c.text((mid, y), f"{100*value:.2f}", 25, "white" if value > .60 else INK, "mm", True)
    c.d.rounded_rectangle((44, 732, 1756, 1174), 18, fill="white", outline=GRID, width=2)
    c.text((76, 779), "C     只比较同一模型对两种来源都判错的相同实例", 27, bold=True)
    paired = {(r["reader"], r["source"]): r for r in read("source_gap/matched")
              if r["method"] == "integrated" and r["attack"] == attack}
    for x, label, shade in ((78, "读图模型", SUB), (280, "共同受损", SUB), (506, "R 来源纠错", BLUE),
                             (757, "自身来源纠错", TEAL), (1040, "自身来源特征更近", TEAL),
                             (1334, "需恢复比例", AMBER), (1590, "实际恢复比例", TEAL)):
        c.text((x, 852), label, 22, shade, "lm" if x == 78 else "mm", True)
    c.d.line((76, 886, 1720, 886), fill=GRID, width=2)
    for i, n in enumerate(MODELS[1:]):
        y = 926+64*i
        c.text((78, y), TITLES[i+1], 23, bold=True)
        left, right = paired[n, "res"], paired[n, "own"]
        for x, value, shade in ((280, left["common"], INK), (506, left["repair"], BLUE),
                                (757, right["repair"], TEAL), (1040, right["closer"], TEAL),
                                (1334, f'{100*float(right["needed"]):.1f}%', AMBER),
                                (1590, f'{100*float(right["restored"]):.1f}%', TEAL)):
            c.text((x, y), value, 26, shade, "mm", True)
    c.text((46, 1220), "橙框表示读图模型与来源相同。下表前四列数字为张数，分母只含干净图判对、两个来源都确有改动且判错的实例。R 为 ResNet-18。", 22, SUB)
    c.text((46, 1273), "后两列按自身来源逐图计算再取中位数。把输入的正确类分数差到干净图分数差的距离设为 100%，分别测回到分界和实际走过的比例。", 22, SUB)
    c.text((46, 1324), "分数差为正确类分数减去最大的错误类分数。比例只在同一分类器内解释，不能直接对应像素误差的减少量。", 22, SUB)
    save(c, "source_"+attack)


if __name__ == "__main__":
    plot("pgd", "PGD-20")
    plot("autoattack", "AutoAttack")
