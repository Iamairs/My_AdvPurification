"""Plot training-regime controls and the independent clean readout diagnostic from archived tables."""
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, rows

MODES = (("fixed", "固定 180 档", AMBER), ("varied", "多档均匀采样", TEAL))
QUERY = "100"


def grid(c, start, top, width, height, ticks):
    def px(value):
        return start+width*(value-ticks[0])/(ticks[-1]-ticks[0])
    for tick in ticks:
        x = px(tick)
        c.d.line((x, top, x, top+height), fill=GRID, width=2)
        c.text((x, top-24), tick, 20, SUB, "mm")
    return px


def capacity():
    scores = {(r["mode"], r["actual"], "krr_"+r["layers"]): float(r["pct"])
              for r in rows("capacity_summary") if r["split"] == "test" and r["route"] == "pgd"}
    for r in rows("matched_readers_capacity_summary"):
        if r["route"] == "pgd":
            _, mode, q, _ = r["method"].split("_")
            scores[mode, q, "mlp_4"] = float(r["mean"])
    groups = {(r["mode"], r["method"]): float(r["pct"]) for r in rows("capacity_alignment/summary")
              if r["layers"] == "123" and r["actual"] == QUERY and r["route"] == "pgd"}
    c = Canvas("15    /    MSTAR SOC     ·     2,425 张     ·     固定 PGD-20     ·     3 对同构 U-Net 训练",
               "相同容量下，训练噪声和读出拟合数据各有多大影响？", (1910, 1150))
    for j in range(2):
        x = 44+925*j
        c.d.rounded_rectangle((x, 167, x+891, 905), 20, fill="white", outline=GRID, width=2)
        title = ("A    推理时改变实际加噪量", "B    固定 100/180，改变拟合数据")[j]
        c.text((x+33, 217), title, 30, bold=True)
        for k, (_, label, color) in enumerate(MODES):
            xx = x+35+245*k
            c.d.rounded_rectangle((xx, 266, xx+32, 283), 4, fill=color)
            c.text((xx+45, 275), label, 23, color, bold=True)
        c.text((x+844, 275), "正确率  (%)", 23, INK, "rm", True)
        pos = grid(c, x+259, 365, 502, 443, (0, 25, 50, 75, 100))
        names = (("前三层核岭", "第四层核岭", "第四层 MLP"),
                 ("训练组 2,334 张", "只校准均值", "校准均值与尺度", "训练子集 413 张", "开发组 413 张"))[j]
        for k in range(6 if j == 0 else 5):
            cy = 400+73*k if j == 0 else 412+86*k
            if j == 0:
                item = ("krr_123", "krr_4", "mlp_4")[k//2]
                q = ("180", "100")[k % 2]
                c.text((x+26, cy), names[k//2], 21, INK)
                c.text((x+236, cy), q+"/180", 20, SUB, "rm")
            else:
                item = ("train_full", "centered", "affine", "subset_mean", "dev_fit")[k]
                c.text((x+230, cy), names[k], 23, INK, "rm", k == 4)
            for i, (mode, _, color) in enumerate(MODES):
                v = scores[mode, q, item] if j == 0 else groups[mode, item]
                y = cy+(-15 if i == 0 else 15)
                end = pos(v)
                c.d.rounded_rectangle((pos(0), y-10, end, y+10), 4, fill=color)
                c.text((end+11, y), f"{v:.2f}", 20, color, bold=True)
        note = ("左侧每组重拟合读出，比较训练方式和推理强度。", "右侧仅前三层核岭。相同张数的两组按类别数量匹配。")[j]
        c.text((x+32, 858), note, 22, SUB)
    c.text((48, 964), "每对网络共享初始参数、训练图顺序及高斯场，均训练 25,000 步。图中为各自正确率的平均值，没有集成模型。", 24, INK)
    c.text((48, 1026), "100/180 只减少实际加噪量，网络条件与噪声扣除幅度保持在 180 档。预测器学习未扩散干净图上的 ResNet-18 响应。", 23, SUB)
    c.text((48, 1085), "右图的校准和开发组拟合额外使用干净开发图。相关结果用于解释分布变化，单独报告。主实验始终用完整训练组拟合。", 23, SUB)
    c.save("capacity")


def history():
    data = {(r["mode"], int(r["step"]), r["split"], r["route"]): r
            for r in rows("capacity_history/summary") if r["layers"] == "123" and r["actual"] == QUERY}
    steps = [5, 10, 15, 20, 25]
    def series(mode, metric, split="val", route="clean"):
        return [float(data[mode, k*1000, split, route][metric]) for k in steps]
    c = Canvas("16    /    MSTAR     ·     413 张开发图     ·     100/180 前三层核岭     ·     两对训练的均值",
               "随着去噪训练推进，特征集中度和开发正确率如何变化？")
    axis = ("去噪训练步数（千步）", steps, steps)
    c.graph(0, "A    干净开发图的特征集中度", *axis, [0, .25, .5, .75, 1],
            [(label, color, series(mode, "concentration")) for mode, label, color in MODES],
            "越接近 1，归一化后的特征越集中在同一方向。")
    curves = []
    for mode, _, color in MODES:
        short = "固定" if mode == "fixed" else "多档"
        curves.append((short+"干净", BLUE if mode == "fixed" else PURPLE, series(mode, "pct")))
        curves.append((short+"受扰", color, series(mode, "pct", "val", "pgd")))
    c.graph(1, "B    干净与固定 PGD-10 开发图正确率  (%)", *axis, [0, 20, 40, 60, 80, 100], curves,
            "各时刻重拟合读出。最终测试统一使用第 25,000 步。")
    c.text((46, 850), "仅 42026 和 42027 有中间快照。集中度是以训练组标准化、按层归一化后，单位向量均值的范数。各时刻只使用训练与开发数据。", 22, SUB)
    c.save("capacity_history")


if __name__ == "__main__":
    capacity()
    history()
