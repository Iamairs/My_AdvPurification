"""Paired chart for schedule and reader deltas on the same deployment inputs."""
from mechanism_plot import Canvas, AMBER, BLUE, GRID, INK, SUB, TEAL, rows

NAMES = (("ddim", "无引导 DDIM"), ("endpoint", "终点 4 次"), ("flat", "全程等强度"),
         ("ramp_matched", "递增，匹配传递量"), ("late", "后 10 步"),
         ("ramp", "固定首步，递增"), ("lag", "前一步引导前更新"),
         ("post", "前一步引导后更新"), ("live", "当前步更新"),
         ("replay", "平行无引导轨迹"), ("anchor", "首步占 75%"))
ROUTES = ("res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")


def main():
    scores = {(r["method"], r["reader"], r["route"]): float(r["pct"]) for r in rows("transfer/scores")}
    values = {(r["method"], r["reader"], r["route"]): r
              for r in rows("transfer/paired") if r["baseline"] == "ddim"}
    c = Canvas("03    /    MSTAR SOC     ·     200 张配对图     ·     180 档 DDIM-20",
               "引导的收益取决于受扰输入的来源和读图模型", (1940, 1220))
    c.text((46, 171), "每列显示相对无引导 DDIM 的准确率变化，单位为百分点。首行给出各列的基线准确率。", 24, SUB)
    c.d.rounded_rectangle((40, 219, 1898, 1095), radius=16, fill="white", outline=GRID, width=2)
    for k, (title, color) in enumerate((("受扰输入来自 ResNet", BLUE), ("受扰输入来自 MobileNet", TEAL))):
        x = 340+750*k
        c.text((x+369, 266), title, 30, color, "mm", True)
        c.d.line((x, 294, x+737, 294), fill=color, width=3)
    columns = [(rt, net) for rt in ROUTES for net in ("resnet", "mobile")]
    for j, (rt, net) in enumerate(columns):
        cx = 430+j*187.5
        c.text((cx, 328), "PGD" if rt.endswith("pgd") else "AA", 22, SUB, "mm")
        c.text((cx, 365), "ResNet" if net == "resnet" else "MobileNet", 23, INK, "mm", True)
    c.text((72, 328), "输入类型", 22, SUB)
    c.text((72, 365), "读图模型", 23, INK, bold=True)
    for j, (name, label) in enumerate(NAMES):
        cy = 421+61*j
        if name in ("ramp", "ddim"):
            c.d.rectangle((44, cy-28, 1893, cy+28), fill="#e9f4f3" if name == "ramp" else "#eaf0f6")
        if name == "lag":
            c.d.line((52, cy-30, 1886, cy-30), fill=GRID, width=2)
        c.text((72, cy), label, 23, INK, bold=name in ("ramp", "ddim"))
        for col, (rt, net) in enumerate(columns):
            cx = 430+col*187.5
            v = values[name, net, rt]
            delta = float(v["delta"])
            if not j:
                c.text((cx, cy), f"{scores[name, net, rt]:.1f}%", 25, INK, "mm", True)
                continue
            bold = float(v["lo"]) > 0 or float(v["hi"]) < 0
            c.text((cx, cy-6), f"{delta:+.1f}" if delta else "0.0", 25, AMBER if delta < 0 else INK, "mm", bold)
            start = cx-42
            c.d.line((start-20, cy+17, start+114, cy+17), fill=GRID, width=3)
            c.d.line((start, cy+13, start, cy+21), fill=SUB, width=2)
            if delta:
                c.d.line((start, cy+17, start+4.4*delta, cy+17), fill=TEAL if delta > 0 else AMBER, width=5)
    c.text((48, 1143), "加粗表示逐图配对的 95% 区间不含零。按类分层抽样 10000 次，未校正多重比较。不同列重复使用同一批 200 张图。", 22, SUB)
    c.text((48, 1186), "全程引导只使用 ResNet。动态更新均按各自时刻拟合读出，除匹配传递量外，各组名义步长总和均为 6 个灰度级。", 22, SUB)
    c.save("guidance")


if __name__ == "__main__":
    main()
