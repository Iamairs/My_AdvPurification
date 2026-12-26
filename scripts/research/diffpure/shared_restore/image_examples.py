"""Visualize representative successes and failures using only frozen output images and paired scores."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import study as s
import frozen
import panels
import cross_reader as cross
import tables
import alignment
import joint_evidence
from plots import Canvas, INK, SUB, GRID, TEAL, BLUE, AMBER, save


def representative(mask, error):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return None
    return int(indices[np.argmin(np.abs(error[indices]-np.median(error[indices])))])


def gray(value):
    pixels = value.squeeze().clamp(0, 1).mul(255).round().byte().numpy()
    return Image.fromarray(pixels).convert("RGB")


def change(edit):
    # Signed changes shown with a single scale for every method and image.
    value = np.clip(edit.squeeze().numpy()*(255./8), -1, 1)
    color = np.asarray([207, 83, 28])[None, None, :]*(value > 0)[:, :, None]
    color += np.asarray([35, 106, 166])[None, None, :]*(value < 0)[:, :, None]
    weight = np.abs(value)[:, :, None]
    result = color*weight+np.full_like(color, 246)*(1-weight)
    return Image.fromarray(result.round().astype(np.uint8))


def strata(route, case, raw, output, clean, y):
    whole, local = alignment.improved(raw, output)
    five = whole & local
    source = route.split("8_")[0] if route != "clean" else "res"
    before, after = raw[source] == y, output[source] == y
    damaged = (clean[source] == y) & ~before & (raw["rmse"] > 0)
    common = joint_evidence.events(y, clean, raw, output, cross.OTHERS)
    return {"typical": np.ones(len(y), dtype=bool), "fix": damaged & after & five,
            "cross": common["repaired_once"], "fidelity": damaged & ~after & five,
            "recognition": damaged & after & ~five, "clean_loss": before & ~after}[case]


def examples(ids, values, methods):
    y = np.array([label for _, label in ids])
    clean = values["clean", "raw"]
    rows, counts = [], []
    primary = methods[-1]
    scenarios = [("res8_pgd", "fix", "纠错且五项改善"), ("res8_autoattack", "cross", "外部读者纠错"),
                 ("mob8_pgd", "fidelity", "结构改善仍判错"), ("res8_pgd", "recognition", "判对但未全改善"),
                 ("clean", "clean_loss", "干净图误改")]
    for rt, case, title in scenarios:
        raw = values[rt, "raw"]
        output = values[rt, primary]
        group = strata(rt, case, raw, output, clean, y)
        i = representative(group, output["rmse"])
        counts.append(dict(route=rt, criterion=case, count=int(group.sum()), sample="" if i is None else ids[i][0]))
        if i is not None:
            rows.append((rt, i, title, int(group.sum())))
    return rows, counts


def plot(plan):
    data = panels.pack()
    methods = ["raw", "pair", "balanced", "integrated"]
    meta = {g: frozen.metadata(g) for g in ("foundation", "selected")}
    ids, values = cross.resolve(list(meta))
    if ids != list(zip(data["ids"], data["y"].tolist())):
        raise ValueError("Unpaired image archive")
    rows, counts = examples(ids, values, methods)
    if not rows:
        raise ValueError("No matching examples")
    c = Canvas("10    /    MSTAR SOC     ·     固定 8/255 输入     ·     原分辨率 128 × 128",
               "相同实例的恢复图、改动和读图结果", (1850, 325+330*len(rows)))
    headings = ["干净原图", "输入", "正反引导 DDIM", "带外部校正", "单主干", "本应改动", "实际改动"]
    for k, label in enumerate(headings):
        c.text((333+k*216, 178), label, 23, INK, "mm", True)
    labels = s.read(s.DOC/"shared_test.json")["classes"]
    detail = []
    for row, (rt, index, title, n) in enumerate(rows):
        top = 207+330*row
        c.d.rounded_rectangle((34, top, 1813, top+311), 12, fill="white", outline=GRID, width=2)
        sid, truth = ids[index]
        reader = "mob" if rt.startswith("mob") else "res"
        case = ("M" if reader == "mob" else "R")+(" · PGD" if rt.endswith("pgd") else " · AA")
        if rt == "clean":
            case = "R · 干净"
        for k, (label, color, size) in enumerate(((title, TEAL, 21), (case, INK, 22), (labels[truth], INK, 23),
                                   (Path(sid).stem, SUB, 18), (f"组内 {n} 张", SUB, 18))):
            c.text((55, top+58+k*44), label, size, color, bold=k in (0, 2))
        j = index//s.BS*s.BS
        pics = {}
        for folder in meta.values():
            batch = frozen.batch(folder, rt, j)
            if batch["ids"][index-j] != sid:
                raise ValueError("Wrong displayed sample")
            pics.update({k: v[index-j] for k, v in batch["pixels"].items() if k in methods})
        ref = data["views"]["clean"][index]
        raw = pics["raw"]
        target = pics["integrated"]
        tiles = [gray(ref), *(gray(pics[m]) for m in methods), change(ref-raw), change(target-raw)]
        for col, image in enumerate(tiles):
            mid = 333+216*col
            c.img.paste(image.resize((194, 194), Image.Resampling.NEAREST), (mid-97, top+15))
            if col >= 5:
                continue
            method = methods[col-1] if col else "clean"
            rec = values[rt, method] if col else values["clean", "raw"]
            pred = int(rec[reader][index])
            others = sum(int(rec[k][index]) == truth for k in cross.OTHERS)
            color = TEAL if pred == truth else AMBER
            c.text((mid, top+237), labels[pred]+"   "+str(others)+"/4", 21, color, "mm", True)
            c.text((mid, top+279), f'{rec["rmse"][index]:.2f}   ·   {rec["ssim"][index]:.3f}', 19, SUB, "mm")
            detail.append(dict(route=rt, sample=sid, true=labels[truth], group=title, method=method,
                               reader=reader, prediction=labels[pred], right_others=others,
                               **{k: rec[k][index] for k in (*tables.METRICS, *cross.NAMES)}))
        rms = lambda z: float(z.square().mean().sqrt())*255
        c.text((1413, top+245), f"RMS   {rms(ref-raw):.2f}", 20, SUB, "mm")
        c.text((1629, top+245), f"RMS   {rms(target-raw):.2f}", 20, SUB, "mm")
    bottom = 207+330*len(rows)
    c.text((48, bottom+20), "每组取单主干输出 RMSE 最接近该组中位数的一张。第一行数字为四个外部模型判对数，类别为来源模型判定。", 22, SUB)
    c.text((48, bottom+68), "下行为相对原图的灰度 RMSE 与 SSIM。右侧两列显示有符号改动，橙色表示变亮，蓝色表示变暗，统一在 ±8 灰度级饱和。", 22, SUB)
    save(c, "examples")
    folder = cross.DEST/plan["tag"]
    tables.write(folder/"example_selection.csv", counts)
    tables.write(folder/"example_details.csv", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan")
    args = p.parse_args()
    plot(s.read(s.paths.ROOT/args.plan))
