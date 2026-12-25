"""Audit the q=100 factorial against both archived controls and show its conditional contrasts."""
import numpy as np

from common import DOC, write_rows
from paired_readouts import draws, paired
from mechanism_plot import Canvas, rows, GRID, INK, TEAL, BLUE, SUB

CASES = ("100_100", "100_180", "180_100", "180_180", "calibrated", "standard")
COMPARISONS = (("100_180", "100_100"), ("180_180", "180_100"), ("180_100", "100_100"),
               ("180_180", "100_180"), ("180_180", "100_100"), ("calibrated", "180_180"),
               ("180_180", "standard"))


def audit():
    data = rows("factor_items")
    totals = {(r["split"], r["route"], r["variant"]): r for r in rows("factor")}
    contrasts = []
    for split in ("val", "test"):
        original = {(r["actual"], r["route"], r["sample"]): r for r in rows(f"noise_matrix_{split}_items")
                    if r["condition"] == "180" and r["actual"] in ("100", "180")}
        for rt in (("clean", "pgd") if split == "val" else ("clean", "pgd", "aa")):
            groups = {v: [r for r in data if (r["split"], r["route"], r["variant"]) == (split, rt, v)]
                      for v in CASES}
            samples = [r["sample"] for r in groups["standard"]]
            labels = np.array([int(r["label"]) for r in groups["standard"]])
            assert len(samples) == len(set(samples)) == (413 if split == "val" else 2425)
            ix = draws(labels, n=5000)
            hits = {}
            for variant, batch in groups.items():
                assert [r["sample"] for r in batch] == samples
                assert np.array_equal([int(r["label"]) for r in batch], labels)
                hits[variant] = np.array([int(r["prediction"]) for r in batch]) == labels
                assert int(totals[split, rt, variant]["correct"]) == int(hits[variant].sum())
                if variant in ("standard", "180_180"):
                    q = "180" if variant == "standard" else "100"
                    assert all(r["prediction"] == original[q, rt, r["sample"]]["joint"] for r in batch)
            for a, b in COMPARISONS:
                contrasts.append(dict(split=split, route=rt, variant=a, baseline=b, **paired(hits[a], hits[b], ix)))
    write_rows(DOC/"factor_paired.csv", contrasts)
    return totals


def plot(values):
    c = Canvas("MSTAR SOC     /     各 2425 张     ·     固定实际加噪 100 档     ·     分组重拟合前三层核岭读出",
               "扣除多少预测噪声，比送入哪个时间条件影响更大")
    for j, (key, title) in enumerate((("clean", "干净"), ("pgd", "固定 PGD"), ("aa", "固定 AA"))):
        left = 44+578*j
        c.d.rounded_rectangle((left, 176, left+554, 775), 18, fill="white", outline=GRID, width=2)
        c.text((left+30, 222), title+"判对率  (%)", 30, bold=True)
        for col, v in enumerate((100, 180)):
            c.text((left+225+198*col, 300), f"扣除 {v}", 23, SUB, "mm", True)
        for row, t in enumerate((100, 180)):
            y = 390+row*155
            c.text((left+70, y), f"条件 {t}", 22, SUB, "mm", True)
            for col, v in enumerate((100, 180)):
                x = left+225+198*col
                score = float(values["test", key, f"{t}_{v}"]["pct"])
                color = "#d9f3ed" if score >= 85 else "#fbe7da"
                c.d.rounded_rectangle((x-92, y-68, x+92, y+68), 13, fill=color)
                c.text((x, y-10), f"{score:.2f}", 35, INK, "mm", True)
                c.text((x, y+29), values["test", key, f"{t}_{v}"]["correct"]+" 张", 20, SUB, "mm")
        diff = lambda t: float(values["test", key, f"{t}_180"]["pct"])-float(values["test", key, f"{t}_100"]["pct"])
        c.text((left+34, 665), "只改扣除系数的增益（百分点）", 23, SUB)
        c.text((left+34, 720), f"条件 100    {diff(100):+.2f}", 23, BLUE, bold=True)
        c.text((left+289, 720), f"条件 180    {diff(180):+.2f}", 23, TEAL, bold=True)
    c.text((46, 827), "条件包含输入信号缩放和去噪网络时刻。扣除使用相应档位在原图尺度的噪声标准差，分别为 43.20 和 81.04 灰度。", 22, SUB)
    c.text((46, 867), "右下格是 100/180。绿色标记判对率至少 85% 的单元格。固定输入复核，未评估对整个组合模型重新优化的输入。", 22, SUB)
    c.save("factor")


if __name__ == "__main__":
    plot(audit())
