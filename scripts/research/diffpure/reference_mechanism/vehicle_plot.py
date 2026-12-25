"""Visualize clean vs perturbed response separately for each held-out serial."""
from mechanism_plot import Canvas, TEAL, AMBER, BLUE, SUB, GRID, INK, rows


def main():
    data = [r for r in rows("vehicle_serial") if r["domain"] == "vv" and r["serial"] != "all"
            and r["level"] == "180" and r["route"] == "pgd"]
    clean = {r["serial"]: r for r in rows("vehicle_serial") if r["domain"] == "vv"
             and r["level"] == "180" and r["route"] == "clean"}
    assert len(data) == 7
    c = Canvas("05    /    MSTAR EOC-2 VV     ·     7 辆新车，3569 张图     ·     180 档",
               "相同类别换一辆车，首步参考的表现可能相差很大", (1790, 1000))
    c.d.rounded_rectangle((46, 174, 1744, 887), radius=18, fill="white", outline=GRID, width=2)
    for x, label, color in [(94, "干净图联合读出", TEAL), (445, "PGD 联合读出", AMBER), (791, "PGD 最近邻读出", BLUE)]:
        c.d.ellipse((x, 213, x+20, 233), fill=color)
        c.text((x+32, 222), label, 25, color, bold=True)
    c.text((1532, 222), "PGD 联合读出", 23, AMBER, "mm", True)
    left, width = 363, 1000
    for i in range(0, 101, 20):
        x = left+i*width/100
        c.text((x, 285), str(i)+"%", 21, SUB, "mm")
        c.d.line((x, 318, x, 848), fill=GRID, width=2)
    for i, row in enumerate(data):
        y = 353+i*76
        c.text((92, y), row["name"]+"   "+row["serial"], 26, INK, bold=True)
        c.text((318, y), row["n"], 22, SUB, "rm")
        k = lambda r, f: left+float(r[f])*width/100
        a, b, d = k(clean[row["serial"]], "joint"), k(row, "joint"), k(row, "nearest")
        c.d.line((b, y, a, y), fill="#a5bec7", width=5)
        for x, color, offset in ((a, TEAL, 0), (b, AMBER, 0), (d, BLUE, 20)):
            c.d.ellipse((x-9, y-9+offset, x+9, y+9+offset), fill=color)
        c.text((1532, y), f"{float(row['joint']):.2f}%", 27, AMBER, "mm", True)
    c.text((92, 286), "车辆", 21, SUB)
    c.text((318, 286), "图数", 21, SUB, "rm")
    c.text((48, 935), "保持原十分类，模型和读出冻结。线段两端对应同车同图的干净和固定 PGD 输入。蓝点为相同首步特征的最近邻基线。", 22, SUB)
    c.save("vehicle")


if __name__ == "__main__":
    main()
