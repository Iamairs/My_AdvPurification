"""Chinese figures generated from archived tables only. Requires Pillow and a CJK font."""
from pathlib import Path
import sys

import tables
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reference_mechanism"))
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE

FIG = tables.DOC.parent/"figures"


def read(stem):
    return tables.read_rows(tables.DOC/(stem+".csv"))


def save(c, label):
    FIG.mkdir(parents=True, exist_ok=True)
    c.img.save(FIG/(label+".png"), optimize=True)


def oracle():
    table = {(r["route"], r["method"]): int(r["correct"]) for r in read("oracle/scores")}
    def series(rt):
        return [100*table[rt, f"fraction_{i/10:.1f}"]/413 for i in range(11)]
    c = Canvas("01    /    MSTAR SOC     ·     开发组 413 张     ·     同实例干净像素替换，仅作诊断",
               "全图消除一半扰动，原分类器仍很难认出目标")
    x = list(range(0, 101, 10))
    c.graph(0, "A     精确减去部分扰动后的正确率  (%)", "全图精确去除的扰动幅度  (%)",
            x, x[::2], [0, 20, 40, 60, 80, 100],
            [("当前 ResNet", BLUE, series("pgd")), ("旧版 ResNet", TEAL, series("old"))],
            "消除 80% 幅度后，两版分别判对 314 和 358 张。", (70, 90))
    c.d.rounded_rectangle((916, 172, 1756, 797), 18, fill="white", outline=GRID, width=2)
    c.text((948, 217), "B     直接恢复局部真值后的正确张数", 29, bold=True)
    c.text((948, 273), "恢复范围", 22, SUB)
    c.text((1438, 273), "当前", 22, BLUE, "mm", True)
    c.text((1640, 273), "旧版", 22, TEAL, "mm", True)
    for i, (k, label) in enumerate([("strong", "只恢复强响应区"), ("near", "强区及周围 5 像素"),
                                    ("wide", "强区及周围 12 像素"), ("except_wide", "仅恢复 12 像素范围外"),
                                    ("except_near", "仅恢复 5 像素范围外"), ("except_strong", "仅恢复强区外")]):
        y = 330+i*65
        if i == 3:
            c.d.line((948, y-33, 1710, y-33), fill=GRID, width=2)
        c.text((948, y), label, 23)
        for cx, rt, color in [(1438, "pgd", BLUE), (1640, "old", TEAL)]:
            v = table[rt, k]
            c.d.rounded_rectangle((cx-74, y-4, cx+24, y+5), 4, fill="#ecf1f5")
            if v:
                c.d.rectangle((cx-74, y-4, cx-74+98*v/413, y+5), fill=color)
            c.text((cx+74, y), v, 24, color, "rm", True)
    c.text((948, 751), "仅修复强响应区，两版都没有判对任何一张。", 22, bold=True)
    c.text((46, 850), "两版 ResNet 各读自己来源的固定 PGD-10。强区约占全图 2%，来自干净原片。左图为沿真实误差方向的插值，右图为直接替换区域。", 23, SUB)
    save(c, "oracle")


def baseline():
    tab = {(r["route"], r["method"], r["reader"]): float(r["pct"]) for r in read("baseline/scores")}
    c = Canvas("02    /    MSTAR SOC     ·     测试组每路 2425 张     ·     相同观测、噪声场、校正步数",
               "合用一套扩散权重后，识别保持接近，图像误差仍大")
    groups = [("raw", "输入"), ("native_ddim", "原始 DiffPure"), ("dual_pair", "双模型 + 正反参考"),
              ("shared_ddim", "共享模型，无引导"), ("shared_pair", "共享模型 + 正反参考")]
    measures = {r["method"]: r for r in read("baseline/fidelity") if r["route"] == "res8_pgd"}
    c.d.rounded_rectangle((44, 178, 1756, 754), 18, fill="white", outline=GRID, width=2)
    c.text((80, 240), "图像输出", 25, SUB, bold=True)
    for j, text in enumerate(["R  PGD  %", "R  AA  %", "M  PGD  %", "M  AA  %", "SSIM  ↑", "强区误差  ↓"]):
        cx = 524+209*j
        c.text((cx, 240), text, 24, SUB, "mm", True)
    c.d.line((78, 284, 1720, 284), fill=GRID, width=2)
    for i, (name, title) in enumerate(groups):
        y = 333+i*88
        if i == 4:
            c.d.rounded_rectangle((64, y-40, 1736, y+40), 8, fill="#e1f4ee")
        c.text((80, y), title, 26, INK, bold=i in (2, 4))
        for j, reader in enumerate(("res", "mob")):
            for a, algo in enumerate(("pgd", "autoattack")):
                cx = 524+209*(j*2+a)
                v = tab[f"{reader}8_{algo}", name, reader]
                c.text((cx, y), f"{v:.2f}", 30, BLUE if j == 0 else TEAL, "mm", i in (2, 4))
        m = measures[name]
        c.text((1360, y), f"{float(m['ssim']):.4f}", 29, AMBER, "mm", i in (0, 4))
        c.text((1569, y), f"{float(m['stable_rmse']):.2f}", 29, AMBER, "mm", i in (0, 4))
    c.text((46, 805), "R 为 ResNet-18，M 为 MobileNet-v1。各自读取针对自身的固定 PGD-20 和标准 AutoAttack，预算均为 8/255。", 23, SUB)
    c.text((46, 851), "右两列在 R 来源 PGD 上计算。强区误差为 0–255 灰度的均方根误差。共享模型减少 2378 万驻留参数，两种正反方案仍各需 22 次前向。", 23, SUB)
    save(c, "shared")


if __name__ == "__main__":
    oracle()
    baseline()
