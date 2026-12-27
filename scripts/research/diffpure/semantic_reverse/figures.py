"""Two explanatory, deterministic figures from the paired validation results."""
import sys
from pathlib import Path
import statistics

from PIL import Image

import summarize as tables

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reference_mechanism"))
from mechanism_plot import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE

FIG = tables.DOC.parent/"figures"


def save(canvas, name):
    FIG.mkdir(parents=True, exist_ok=True)
    canvas.img.save(FIG/(name+".png"), optimize=True)


def comparison():
    table = {r["method"]: r for r in tables.rows("target/scores") if r["route"] == "old"}
    rows = [("single_180", "180 档单条"), ("anti_180", "180 档正反均值"),
            ("single_20", "20 档单条"), ("anti_20", "20 档正反均值")]
    c = Canvas("MSTAR  SOC     /     开发集各类 10 张，共 100 张     /     旧版 ResNet-18 来源     /     校正前",
               "降噪轨迹取均值，抵消了哪一部分误差？", (1630, 770))
    c.d.rounded_rectangle((40, 164, 1590, 627), 18, fill="white", outline=GRID, width=2)
    panels = [(336, 400, "干净图处理误差", "均方误差，灰度²", "clean_mse", 820., TEAL),
              (875, 270, "受扰与干净的输出差", "同一噪声下的均方差，灰度²", "paired_mse", 53., AMBER),
              (1280, 165, "旧版模型判对", "受扰输入，张数", "actual_read", 100., BLUE)]
    c.text((72, 218), "恢复方式", 26, bold=True)
    c.text((72, 259), "每条完整 20 步", 21, SUB)
    for x, w, heading, unit, k, upper, color in panels:
        c.text((x, 218), heading, 26, color, bold=True)
        c.text((x, 259), unit, 20, SUB)
    for i, (method, label) in enumerate(rows):
        y = 328+i*78
        if i == 2:
            c.d.line((72, y-39, 1550, y-39), fill=GRID, width=2)
        c.text((72, y), label, 25, INK, bold=True)
        for x, w, _, _, k, upper, color in panels:
            v = float(table[method][k])
            c.d.rectangle((x, y-10, x+w, y+10), fill="#edf2f6")
            if v > 0:
                c.d.rectangle((x, y-10, x+max(2, round(v*w/upper)), y+10), fill=color)
            c.text((x+w+15, y), f"{v:.2f}" if k != "actual_read" else f"{int(v)}", 23, color, bold=True)
    c.text((51, 674), "20 档正反均值让干净图的误差显著降低，但受扰与干净之间仍有大幅差异。", 27, bold=True)
    c.text((51, 725), "两列各用独立刻度，按列比较。同噪声输出差衡量输入变化的传递。完整均方误差还含交叉项。", 22, SUB)
    save(c, "components")


def example():
    import torch
    import cohort as cohort
    import noise_pair as runs

    torch.set_num_threads(2)
    meta = cohort.s.read(runs.DEST/"protocol.json")
    rows = tables.rows("noise/items")
    by_key = {(r["sample"], r["route"], r["method"]): r for r in rows}
    keys = [r["sample"] for r in rows if r["route"] == "old" and r["method"] == "anti_20"]
    mid = statistics.median(float(by_key[s, "old", "anti_20"]["rmse"]) for s in keys)
    i = min(range(len(keys)), key=lambda j: abs(float(by_key[keys[j], "old", "anti_20"]["rmse"])-mid))
    j = (i//cohort.s.BS)*cohort.s.BS
    packet = cohort.s.load(runs.ROOT/f"{j:04d}.pt", [cohort.s.json_hash(meta), j])
    sid = keys[i]
    if packet["ids"][i-j] != sid:
        raise ValueError("Wrong pairing")
    labels = cohort.s.read(cohort.s.DOC/"shared_val.json")["classes"]
    target = labels[int(by_key[sid, "old", "anti_20"]["label"])]
    c = Canvas(f"MSTAR  SOC    /    {Path(sid).stem}    /    真实类别  {target}    /    旧版 ResNet-18 读图    /    校正前",
               "同一原片、同一组噪声，受扰前后有什么差别？", (1590, 1128))
    groups = [("raw", "输入"), ("single_180", "180 档单条"), ("anti_180", "180 档正反均值"),
              ("anti_20", "20 档正反均值")]
    c.d.rounded_rectangle((40, 162, 1550, 986), 16, fill="white", outline=GRID, width=2)
    for n, (key, title) in enumerate(groups):
        x = 340+n*335
        c.text((x, 212), title, 26, INK, "mm", True)
        values = [packet["images"][rt][key][i-j, 0] for rt in ("clean", "old")]
        for m, z in enumerate([*values, .5+4*(values[1]-values[0])]):
            y = 247+245*m
            img = Image.fromarray((255*z.clamp(0, 1)).round().byte().numpy())
            c.img.paste(img.resize((190, 190), Image.Resampling.NEAREST), (x-95, y))
            if n == 0:
                c.text((67, y+90), ["干净图", "受扰图", "输出差"][m], 24, bold=True)
            if m < 2:
                r = by_key[sid, ("clean", "old")[m], key]
                pred = labels[int(r["other"])]
                c.text((x, y+211), f"{pred}    误差 {float(r['rmse']):.2f}", 20, TEAL if pred == target else AMBER, "mm", True)
            else:
                rms = float((values[1]-values[0]).square().mean().sqrt())*255
                c.text((x, y+211), f"两路差异 {rms:.2f}", 20, SUB, "mm")
    c.text((49, 1031), "在旧版模型来源的 100 张图中，按 20 档正反输出误差最接近中位数选例，未按判别结果挑图。", 23, INK)
    c.text((49, 1080), "前两行的误差均相对干净原片。末行显示受扰减干净的像素差，放大 4 倍，灰色为零。数值为灰度均方根。", 21, SUB)
    save(c, "illustration")
    print("example", sid)


if __name__ == "__main__":
    comparison()
    example()
