"""Plot same-instance transfer to the reconstruction and time-averaged GPU utilization."""
from statistics import mean

from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, read, save


def amplification():
    c = Canvas("05    /    MSTAR SOC     ·     开发组每路 413 张     ·     严格单主干，不在推理时调用分类器",
               "放大同一组图像残差，判对数和全图误差同时上升")
    x = [1., 1.25, 1.5, 2., 2.5, 3.]
    values = {}
    for model in ("feature", "restore"):
        table = read(f"dev_gain/mixed_{model}_2611/scores")
        for r in table:
            name = r["method"]
            if name == "raw_output" or name.startswith("all_"):
                k = float(name.split("_")[1]) if name != "raw_output" else 1.
                values[model, r["route"], k] = r
    def series(key):
        lines = []
        for mode, title, rt, color in (("feature", "特征·当前", "pgd", BLUE),
                                     ("feature", "特征·旧版", "old", TEAL),
                                     ("restore", "重建·当前", "pgd", AMBER),
                                     ("restore", "重建·旧版", "old", PURPLE)):
            measure = ("res" if rt == "pgd" else "other") if key == "hits" else key
            lines.append((title, color, [float(values[mode, rt, k][measure]) for k in x]))
        return lines
    caption = "统一放大倍数，最后限制在 8/255 内"
    c.graph(0, "A     对应来源判对的张数  ↑", caption, x, x, [0, 80, 160, 240, 320], series("hits"),
            "当前来源有特征损失的一组从 23 张升到 291 张。")
    c.graph(1, "B     全图灰度 RMSE  ↓", caption, x, x, [5.5, 5.85, 6.2, 6.55, 6.9], series("rmse"),
            "同一组的全图误差从 5.80 升到 6.78。")
    c.text((46, 850), "每条线固定同一套权重和输入，仅改变残差幅度。特征损失组同时含语义监督和解码反馈，因此组间差异不能单独归于特征损失。", 22, SUB)
    save(c, "gain_tradeoff")


def load_chart():
    c = Canvas("06    /    RTX 4090     ·     物理 GPU 0     ·     四次独立训练的运行采样",
               "捕获前反向计算后，训练时的平均利用率超过 93%")
    labels = [("feature_eager", "普通执行", AMBER, 1451.1), ("feedback_graph", "解码反馈", BLUE, 360.7),
              ("aux_graph", "辅助监督", TEAL, 360.3), ("restore_graph", "仅重建", PURPLE, 303.7)]
    data = read("performance/load")+read("performance/ablation")
    table = {k: [r for r in data if r["training"] == k] for k, *_ in labels}
    curves = [(title, color, [int(r["util_pct"]) for r in table[k]]) for k, title, color, _ in labels]
    c.graph(0, "A     GPU 利用率  (%)", "间隔约一秒的采样序号", list(range(1, 21)), [1, 5, 10, 15, 20],
            [0, 20, 40, 60, 80, 100], curves, "前一组末段和后续三组起始各取连续 20 个样本。")
    c.d.rounded_rectangle((916, 172, 1756, 797), 18, fill="white", outline=GRID, width=2)
    c.text((948, 217), "B     同批大小的训练循环耗时", 29, bold=True)
    for x, label in ((949, "组别"), (1160, "利用率"), (1360, "显存 MiB"), (1560, "6000 步")):
        c.text((x, 304), label, 23, SUB)
    for i, (key, title, color, seconds) in enumerate(labels):
        y = 386+i*81
        fields = [title, f"{mean(float(r['util_pct']) for r in table[key]):.1f}%",
                  f"{mean(float(r['used_mib']) for r in table[key]):.0f}", f"{seconds:.1f} 秒"]
        for x, value in zip([949, 1160, 1360, 1560], fields):
            c.text((x, y), value, 26, color if x < 1200 else INK, bold=True)
        c.d.line((948, y+40, 1710, y+40), fill=GRID, width=2)
    c.text((948, 744), "训练目标有差别。运行时长比还包含各损失项的额外开销。", 22, SUB)
    c.text((46, 850), "四组分别在相同目标下对齐普通执行与 CUDA Graph。前五个优化步的损失、梯度范数、AdamW 状态、参数与 EMA 均一致。", 22, SUB)
    save(c, "utilization")


if __name__ == "__main__":
    amplification()
    load_chart()
