"""Case selection fixed by decision transitions, then median image change within each group."""
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from common import DOC, begin, json_hash, load, read, write_rows
import transfer as tf
from mechanism_plot import Canvas, INK, TEAL, AMBER, SUB, rows

SCALE = 48


def correct(row, key="resnet"):
    return row[key] == row["label"]


def select():
    data = {}
    for stem in ("base", "ramp", "lag"):
        for r in rows("transfer/"+stem):
            data[r["route"], r["method"], r["sample"]] = r
    ids = [sid for route, name, sid in data if (route, name) == ("clean", "raw")]
    assert len(set(ids)) == len(ids) == 200
    groups = [
        ("res8_pgd", "两个分类器都被纠正",
         lambda d, b, l: not correct(d) and correct(b) and not correct(d, "mobile") and correct(b, "mobile")),
        ("res8_pgd", "固定参考纠正，更新后仍错",
         lambda d, b, l: not correct(d) and correct(b) and not correct(l) and correct(d, "mobile")),
        ("res8_pgd", "两个分类器都未恢复",
         lambda d, b, l: not any(correct(r, k) for r in (d, b) for k in ("resnet", "mobile"))),
        ("clean", "干净图被误改",
         lambda d, b, l: correct(d) and not correct(b)),
    ]
    chosen = []
    for rt, title, mask in groups:
        pool = []
        for j, sid in enumerate(ids):
            d, b, l = [data[rt, name, sid] for name in ("ddim", "ramp", "lag")]
            if mask(d, b, l):
                pool.append((float(b["change"]), sid, j))
        mid = median(r[0] for r in pool)
        change, sid, j = min(pool, key=lambda a: (abs(a[0]-mid), a[1]))
        chosen.append(dict(title=title, route=rt, sample=sid, index=j, n=len(pool),
                           median_change=mid, change=change, amplification=SCALE))
    return chosen, data


def main():
    spec = begin()
    labels = spec["classifier"]["classes"]
    _, _, cohort, _ = tf.readers(spec, "cpu")
    protocol = read(tf.DEST/"protocol.json")
    assert protocol["data"] == json_hash(cohort)
    identity = json_hash(protocol)
    chosen, data = select()
    canvas = Canvas("04    /    MSTAR SOC     ·     200 张配对图     ·     180 档 DDIM-20",
                    "像素改动很小，分类结果可能相反", (1990, 1830))
    names = ("原始干净图", "实际输入", "首步预测图", "无引导末图", "首步固定引导", "上一时刻更新", "固定与无引导之差")
    size, x0, pitch = 248, 48, 274
    for i, caption in enumerate(names):
        canvas.text((x0+pitch*i+size/2, 184), caption, 25, INK, "mm", True)
    log = []
    for row, item in enumerate(chosen):
        rt, index, sid = item["route"], item["index"], item["sample"]
        j, i = (index//10)*10, index%10
        b = tf.inputs(cohort, j)
        assert b["ids"][i] == sid
        y = int(b["labels"][i])
        images = [b["views"]["clean"]["x"][i], b["views"][rt]["x"][i]]
        def source(method):
            return load(tf.ROOT/method/f"{j:04d}.pt", [identity, method, j])["images"][rt][i]
        images += [source("base"), b["views"][rt]["z"][i], source("ramp"), source("lag")]
        images.append((images[4]-images[3]).abs().mul(SCALE).clamp(0, 1))
        case = data[rt, "ramp", sid]
        top = 225+row*377
        route_name = "干净" if rt == "clean" else "ResNet PGD"
        label = f"{row+1}    {item['title']}    ·    组内 {item['n']} 张    ·    {route_name}    ·    {sid}    ·    真实类别 {labels[y]}    ·    首步参考 {labels[int(case['reference'])]}"
        canvas.text((48, top+15), label, 23, INK, bold=True)
        for k, image in enumerate(images):
            x = x0+pitch*k
            pix = (image.squeeze(0).numpy()*255).round().astype(np.uint8)
            canvas.img.paste(Image.fromarray(pix).resize((size, size), Image.Resampling.NEAREST), (x, top+50))
            if k < 6:
                name = ("raw", "raw", "first", "ddim", "ramp", "lag")[k]
                r = data["clean" if k == 0 else rt, name, sid]
                r1, r2 = int(r["resnet"]), int(r["mobile"])
                canvas.text((x+size/2-9, top+328), labels[r1], 21, TEAL if r1 == y else AMBER, "rm", True)
                canvas.text((x+size/2, top+328), "/", 18, SUB, "mm")
                canvas.text((x+size/2+9, top+328), labels[r2], 21, TEAL if r2 == y else AMBER, "lm", True)
                log.append(dict(**item, column=k, caption=names[k], label=y, resnet=r1, mobile=r2,
                                rmse=r["rmse"], ssim=r["ssim"], first_reference=case["reference"]))
            else:
                canvas.text((x+size/2, top+328), f"RMS   {item['change']:.3f}", 22, SUB, "mm", True)
    canvas.text((48, 1759), "图下依次为 ResNet / MobileNet 的预测，绿色为正确，橙色为错误。差分取绝对值放大 48 倍，RMS 按原始灰度计算。", 23, SUB)
    canvas.text((48, 1800), "每组取改图 RMS 最接近组内中位数的样本，平局按文件名选择。组别用于展示不同现象，不能用入选图估计成功率。", 22, SUB)
    write_rows(DOC/"image_selection.csv", log)
    canvas.save("examples")


if __name__ == "__main__":
    main()
