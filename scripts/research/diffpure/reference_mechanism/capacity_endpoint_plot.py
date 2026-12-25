"""Plot same-budget reference effects and paired classification changes from archived rows."""
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, BLUE, PURPLE, AMBER, rows

SOURCES = ("res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")


def main():
    effects = {(r["reader"], r["route"]): r for r in rows("capacity_endpoint/paired")
               if r["split"] == "full" and r["method"] == "pair2" and r["baseline"] == "native_pair2"}
    shared = {r["route"]: r for r in rows("capacity_endpoint/common_errors") if r["reference"] == "miss_hit"}
    title = "17    /    MSTAR SOC     ·     2,425 张     ·     正反观测 100/180     ·     第四层 MLP"
    c = Canvas(title, "换用多档训练的首步参考，收益能否传给另一个分类器？", (1910, 1150))
    for x in (45, 998):
        c.d.rounded_rectangle((x, 165, x+(928 if x == 45 else 866), 917), 20, fill="white", outline=GRID, width=2)
    c.text((78, 221), "A    相对原生参考的全量正确率变化", 29, bold=True)
    c.text((78, 274), "同一输入逐图配对    ·    95% 区间    ·    单位为百分点", 23, SUB)
    px = lambda t: 315+(t+1)*78
    for tick in range(-1, 5):
        x = px(tick)
        c.d.line((x, 344, x, 827), fill=SUB if not tick else GRID, width=2)
        c.text((x, 320), tick, 20, SUB, "mm")
    for j, (reader, label, prefix, color) in enumerate((
        ("reference", "直接分类", "res8", PURPLE), ("resnet", "R 读末图", "res8", BLUE),
        ("mobile", "M 读末图", "mob8", TEAL))):
        for k, (suffix, name) in enumerate((("pgd", "PGD"), ("autoattack", "AA"))):
            entry = effects[reader, prefix+"_"+suffix]
            v, lo, hi = [float(entry[field]) for field in ("net_pp", "lo", "hi")]
            if not -1 <= lo <= v <= hi <= 4:
                raise ValueError(f"Check axis range {entry}")
            y = 385+j*166+k*66
            c.text((78, y), label, 23, color, bold=True)
            c.text((278, y), name, 22, SUB, "rm")
            c.d.line((px(lo), y, px(hi), y), fill=color, width=5)
            for x in (px(lo), px(hi)):
                c.d.line((x, y-10, x, y+10), fill=color, width=3)
            x = px(v)
            c.d.ellipse((x-9, y-9, x+9, y+9), fill=color)
            c.text((943, y), f"{v:+.2f}  [{lo:.2f}, {hi:.2f}]", 21, INK, "rm", True)
    c.text((78, 864), "直接分类与 R 读 R 来源输入，M 读 M 来源输入。", 22, SUB)
    c.text((1032, 221), "B    只看两者原来都读错的同一批图", 29, bold=True)
    c.text((1032, 274), "限定参考从错变对，统计更换参考后谁读对了末图。", 22, SUB)
    colors = (TEAL, BLUE, PURPLE, AMBER)
    fields = ("both_correct", "only_resnet", "only_mobile", "neither")
    for j, label in enumerate(("都对", "仅 R 对", "仅 M 对", "都错")):
        x = 1040+193*j
        c.d.rounded_rectangle((x, 330, x+31, 347), 4, fill=colors[j])
        c.text((x+44, 339), label, 22, colors[j], bold=True)
    for j, rt in enumerate(SOURCES):
        entry = shared[rt]
        counts = [int(entry[k]) for k in fields]
        n = int(entry["both_wrong_before"])
        if sum(counts) != n or not n:
            raise ValueError(f"Unexpected intersection {rt}")
        y = 411+110*j
        source = ("R" if j < 2 else "M")+" 来源 "+("PGD" if j%2 == 0 else "AA")
        c.text((1032, y), source+f"   ·   {n} 张", 23, bold=True)
        c.text((1828, y), "   /   ".join(str(t) for t in counts), 23, SUB, "rm", True)
        x = 1034
        for color, v in zip(colors, counts):
            w = 790*v/n
            if v:
                c.d.rectangle((x, y+26, x+w-1, y+53), fill=color)
                x += w
    c.text((1032, 864), "条形按组内比例绘制，右上数字依图例顺序列出张数。", 22, SUB)
    c.text((46, 969), "R 是参与构造参考和校正的 ResNet-18，M 是独立的 MobileNet。两种图像路径都只运行一次原生 DDIM-20，再校正 10 次，每次步幅 0.6。", 23, INK)
    c.text((46, 1026), "新参考使用事先指定的多档去噪模型 42026 和配套的读出 2501。左图显示固定输入上的配对差值，未反映其他训练种子或新的输入来源。", 23, SUB)
    c.text((46, 1084), "右图为事后选取的交集，不能用作总体正确率。参考与 R 使用同一个分类头，参考变对本身就偏向 R。", 23, SUB)
    c.save("capacity_endpoint")


if __name__ == "__main__":
    main()
