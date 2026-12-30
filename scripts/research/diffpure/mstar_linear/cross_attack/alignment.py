"""Plot between-chip class structure and readout changes on a fixed raw-failure cohort."""
from __future__ import annotations

from statistics import mean

from figures import ATTACKS, B, DIM, G, INK, NAMES, R, RULE, page, panel, save, text
from verify import table, verify_extension, verify_failures, verify_main


def draw_alignment():
    rows = {(v["source"], v["attack"], v["stage"]): v for v in table("signal")}
    failures = {(v["stage"], v["head"]): v for v in table("failure_cohorts")
                if v["cohort"] == "both_failed"}
    attacks = [a for a in ATTACKS if a.endswith("_8_255")]
    img, d = page(1700, 1365, "受扰图还保留同类特征，为什么干净线性头会判错？",
                  "线性 MSTAR    /    PGD-20、FGSM、AutoAttack 均为 8/255    /    同类内积优势 = 同类平均内积 − 异类平均内积")
    panel(d, (36, 150, 1086, 835), "01    比较不同原片的特征，避开同一张图的自相关")
    text(d, (59, 241), "模型", 20, DIM)
    text(d, (234, 241), "攻击", 20, DIM)
    text(d, (446, 224), "受扰与受扰", 20, INK, "mm", True)
    text(d, (446, 254), "原输入", 18, DIM, "mm")
    text(d, (807, 222), "干净与受扰", 20, INK, "mm", True)
    text(d, (651, 255), "●  原输入", 19, R, "mm", True)
    text(d, (923, 255), "●  强扣除", 19, G, "mm", True)
    def axis(v):
        return round(596 + (v+.65)*372/1.75)
    for tick in (-.5, 0., .5, 1.):
        x = axis(tick)
        d.line((x, 282, x, 745), fill=DIM if not tick else RULE, width=2)
        text(d, (x, 763), f"{tick:g}", 17, DIM, "mm")
    for i, (key, name) in enumerate(NAMES.items()):
        top = 298 + 115*i
        if i:
            d.line((58, top-18, 1060, top-18), fill=RULE, width=1)
        text(d, (59, top+38), name, 20, INK, bold=True)
        for j, attack in enumerate(attacks):
            y = top + j*38
            a, b = (rows[key, attack, k] for k in ("raw", "first"))
            baseline = float(a["within_attacked"])
            before, after = (float(r["clean_attacked"]) for r in (a, b))
            text(d, (234, y), ATTACKS[attack], 18)
            text(d, (446, y), f"{baseline:.2f}", 20, B, "mm", True)
            lo, hi = axis(before), axis(after)
            d.line((lo, y, hi, y), fill="#aec1cc", width=3)
            for x, color in ((lo, R), (hi, G)):
                d.ellipse((x-6, y-6, x+6, y+6), fill=color)
            d.rectangle((lo-56, y-11, lo-11, y+11), fill="white")
            text(d, (lo-14, y), f"{before:.2f}", 17, R, "rm")
            text(d, (hi+14, y), f"{after:.2f}", 17, G)
    text(d, (59, 803), "每组 200 个编号。各列均除以本处理域的干净同类内积优势。负值表示异类平均更相似。", 19, DIM)

    panel(d, (1107, 150, 1664, 835), "02    干净类别差异也会改变")
    text(d, (1132, 242), "干净同类内积优势相对未处理时的比值", 20, DIM)
    for i, (key, name) in enumerate(NAMES.items()):
        y = 299 + 113*i
        text(d, (1133, y), name, 19, INK, bold=True)
        for j, (tag, label, color) in enumerate((("first", "强扣除", G), ("train_zero", "标定", B))):
            v = mean(float(rows[key, a, tag]["clean_relative_to_raw"]) for a in attacks)
            cy = y + 34 + j*31
            text(d, (1133, cy), label, 18, color)
            d.rounded_rectangle((1221, cy-7, 1521, cy+7), 5, fill="#eaf0f3")
            d.rounded_rectangle((1221, cy-7, 1221 + 280*v, cy+7), 5, fill=color)
            d.line((1501, cy-12, 1501, cy+12), fill=DIM, width=2)
            text(d, (1631, cy), f"{v:.3f}", 19, color, "rm", True)
    text(d, (1133, 770), "竖线为 1。各读者使用同一批干净原片。", 18, DIM)
    text(d, (1133, 802), "特征缩放也影响比值，不能用它代替正确率。", 18, DIM)

    n = int(failures["raw", "probe"]["n_ids"])
    panel(d, (36, 856, 1664, 1250), f"03    只看原图两种头都判对、受扰后全部判错的 {n} 张原片")
    text(d, (61, 948), "固定同一批编号。每张有 4 个来源 × 3 种攻击。左图统计逐条件准确率，右图要求同一原片全部通过。", 20, DIM)
    stages = (("noise100", "probe", "单独加噪 · 干净线性头"), ("offline", "pixel_frozen", "冻结响应 · 干净线性头"),
              ("first", "original", "强扣除 · 原头"), ("first", "probe", "强扣除 · 干净线性头"),
              ("train_zero", "probe", "标定 · 干净线性头"))
    for i, (stage, head, label) in enumerate(stages):
        y = 1004 + i*49
        r = failures[stage, head]
        text(d, (62, y), label, 20, INK, bold=(i >= 3))
        for x, count, scale, unit, color in ((350, int(r["correct"]), int(r["decisions"]), True, B),
                                             (1050, int(r["all_correct"]), n, False, G)):
            end = x + 425 * count/scale
            d.rounded_rectangle((x, y-10, x+425, y+10), 5, fill="#eaf0f3")
            if count:
                d.rounded_rectangle((x, y-10, end, y+10), min(5, (end-x)/2), fill=color)
            display = f"{100*count/scale:.2f}%  ({count}/{scale})" if unit else f"{count}/{scale} 张"
            text(d, (x+444, y), display, 19, color, "lm", True)
    text(d, (48, 1290), "上方基于全样本的同类内积优势，不使用分类头。强扣除为实际加噪 100 档、网络条件和扣除量 180 档。", 21, DIM)
    text(d, (48, 1330), "下方为事后筛选的子集，冻结响应需要干净原片。各处理域的线性头仅用同处理的干净训练图拟合。", 21, DIM)
    save(img, "alignment")


if __name__ == "__main__":
    inputs, decisions = verify_main()
    verify_extension(inputs, decisions)
    verify_failures(inputs, decisions)
    draw_alignment()
