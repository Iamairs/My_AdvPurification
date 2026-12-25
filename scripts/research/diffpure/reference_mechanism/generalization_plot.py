"""Plot measured sensitivity to translation and a held-out vehicle split, from recorded decisions."""
from mechanism_plot import Canvas, BLUE, SUB, INK, GRID, rows


def main():
    c = Canvas("MSTAR     /     位移 200 张     ·     车型变体 3569 张     ·     固定 ResNet PGD 输入",
               "换车和移动目标后，原位的高准确率仍有明显损失", (1800, 1000))
    left = 44
    for i, caption in enumerate(("A     人工平移后判对率  (%)", "B     未见车辆判对率  (%)")):
        x = left+i*872
        c.d.rounded_rectangle((x, 170, x+840, 855), 18, fill="white", outline=GRID, width=2)
        c.text((x+30, 218), caption, 29, bold=True)
    offsets = [(0, 0), (2, -2), (4, -4), (8, -8), (-8, 8), (0, 12), (12, 0), (7, -5), (-11, 3)]
    def cell(x, y, value, w=160):
        colors = ["#fff1e7", "#f2f4f4", "#e7f2ef", "#d4eee7", "#b7e5d9"]
        index = sum(value >= k for k in (45, 60, 75, 90))
        c.d.rounded_rectangle((x-w/2, y-21, x+w/2, y+21), radius=6, fill=colors[index])
        c.text((x, y), f"{value:.1f}", 22, INK, "mm", True)
    vals = {(int(r["dy"]), int(r["dx"]), r["method"]): float(r["pct"])
            for r in rows("position_generalization") if r["route"] == "res8_pgd"}
    c.text((left+95, 287), "(下，右)", 22, SUB, "mm")
    cols = ("once", "fixed", "shift", "q100_t180")
    for j, tag in enumerate(("原位单次", "原位多次", "平移增广", "100/180")):
        c.text((left+251+158*j, 287), tag, 21, BLUE if j == 3 else SUB, "mm", True)
    for i, (dy, dx) in enumerate(offsets):
        y = 344+i*54
        c.text((left+95, y), f"({dy}, {dx})", 21, INK, "mm")
        for j, col in enumerate(cols):
            cell(left+251+158*j, y, vals[dy, dx, col], w=146)
    m = {r["group"]: float(r["mean"]) for r in rows("condition_external_mlp")
         if r["actual"] == "100" and r["domain"] == "vehicle" and r["route"] == "pgd" and r["layers"] == "4"}
    k = {r["group"]: float(r["pct"]) for r in rows("condition_external")
         if r["actual"] == "100" and r["domain"] == "vehicle" and r["route"] == "pgd" and r["method"] == "krr_123"}
    hist = [r for r in rows("vehicle_serial") if r["level"] == "180" and r["domain"] == "vv"
            and r["route"] == "pgd" and r["serial"] != "all"]
    x = left+872
    for j, tag in enumerate(("型号与序列号", "原核岭", "新核岭", "新 MLP")):
        c.text((x+[144, 355, 532, 707][j], 287), tag, 22, BLUE if j else SUB, "mm", True)
    assert len(hist) == 7
    for i, r in enumerate(hist):
        y, sid = 348+i*66, r["serial"]
        c.text((x+144, y), r["name"]+"-"+sid, 22, INK, "mm")
        for j, value in enumerate((float(r["joint"]), k[sid], m[sid])):
            cell(x+355+176*j, y, value)
    c.text((x+36, 807), "各车 426–573 张。所有车辆都按原 10 个类别判断。", 22, SUB)
    c.text((46, 903), "左图均为前三层核岭。前三列在 180/180 下训练，每张干净图依次提供 1、4、4 个观测。最后一列仅用原位单次训练。", 22, SUB)
    c.text((46, 951), "右图的原核岭使用 180/180。新核岭与新 MLP 使用 100/180，分别取前三层与第四层。MLP 为三个训练种子的准确率均值。", 22, SUB)
    c.save("generalization")


if __name__ == "__main__":
    main()
