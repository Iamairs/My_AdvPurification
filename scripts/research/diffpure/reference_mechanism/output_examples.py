"""Show image results from registered outcome groups, selected by median input correction."""
from statistics import median

import numpy as np
from PIL import Image

from common import begin, evaluation, json_hash, load, read, write_rows
import local_full as run
from image_outcomes import table
from mechanism_plot import Canvas, INK, TEAL, AMBER, SUB

R, M = "resnet", "mobile"


def chosen_examples(data, ids):
    def correct(r, method, reader=R):
        return r[method][reader] == r[method]["label"]

    def ref(r):
        return correct(r, "raw", "reference")
    cases = (
        ("res8_pgd", "输入校正成功，B3 读错",
         lambda r: ref(r) and correct(r, "raw_15") and not correct(r, "generated")),
        ("res8_pgd", "参考错误，B3 未保留无引导的正确判定",
         lambda r: not ref(r) and correct(r, "ddim") and not correct(r, "generated")),
        ("mob8_pgd", "输入校正后 R 对 M 错，B3 让 M 判对",
         lambda r: correct(r, "raw_15") and not correct(r, "raw_15", M) and correct(r, "generated", M)),
        ("clean", "干净图原本正确，参考和 B3 都错",
         lambda r: correct(r, "raw") and not ref(r) and not correct(r, "generated")),
    )
    for route, title, mask in cases:
        candidates = [(float(data[route, sid]["raw_15"]["change"]), sid, j)
                      for j, sid in enumerate(ids) if mask(data[route, sid])]
        if not candidates:
            raise ValueError(f"No cases matching {title}")
        midpoint = median(v[0] for v in candidates)
        change, sid, j = min(candidates, key=lambda a: (abs(a[0]-midpoint), a[1]))
        yield dict(title=title, route=route, sample=sid, index=j, n=len(candidates),
                   median_change=midpoint, change=change, amplification=12)


def source_images(meta, cohort, views, chosen):
    i, rt = chosen["index"], chosen["route"]
    j = i//meta["batch"]*meta["batch"]
    batch = load(run.ROOT/f"{j:04d}.pt", [json_hash(meta), j])
    extra = {k: v[i-j] for k, v in batch["images"][rt].items()}
    common = run.sw.MAP.get(rt)
    if common is not None:
        extra["ddim"] = cohort[common][i]
        generated = load(run.fi.ROOT/"mlp"/f"{j:04d}.pt", [meta["parent"], "mlp", j])
        extra["generated"] = generated["images"][common][i-j]
    extra["raw"] = views[rt][i]
    extra["clean"] = views["clean"][i]
    extra["diff"] = ((extra["raw_15"]-extra["raw"]).abs()*chosen["amplification"]).clamp(0, 1)
    return extra


def main():
    spec = begin()
    labels = spec["classifier"]["classes"]
    _, _, transfer, _ = run.fi.readers(spec, "cpu")
    cohort = evaluation(spec)
    ids, _, views, _ = run.sw.cases(spec, run.sw.cohort(spec, "test", "cpu"), transfer)
    meta = read(run.DEST/"protocol.json")
    if json_hash(ids) != meta["split"] or ids != cohort["ids"]:
        raise ValueError("Unexpected sample ordering")
    data = table()
    c = Canvas("12    /    MSTAR SOC     ·     2,425 张     ·     固定 100/180 第四层 MLP 参考",
               "相同的参考，改在原图、反向链或末图会怎样？", (2010, 1910))
    columns = (("clean", "干净原图"), ("raw", "实际输入"), ("raw_15", "原图校正"), ("diff", "校正量绝对值 ×12"),
               ("ddim", "无引导末图"), ("generated", "链内引导 B3"), ("end_06", "末图再校正"))
    step, size = 277, 256
    for i, (_, caption) in enumerate(columns):
        c.text((46+i*step+size/2, 184), caption, 24, INK, "mm", True)
    log = []
    for row, chosen in enumerate(chosen_examples(data, ids)):
        rt, sid = chosen["route"], chosen["sample"]
        group, images = data[rt, sid], source_images(meta, cohort, views, chosen)
        y, ref = int(group["raw"]["label"]), int(group["raw"]["reference"])
        top = 231+row*389
        kind = {"res8_pgd": "R 来源 PGD", "mob8_pgd": "M 来源 PGD", "clean": "干净输入"}[rt]
        line = (f"{row+1}    {chosen['title']}    ·    组内 {chosen['n']} 张    ·    {kind}    ·    {sid}"
                f"    ·    真实 {labels[y]}    ·    参考 {labels[ref]}")
        c.text((46, top+8), line, 24, INK, bold=True)
        for k, (method, _) in enumerate(columns):
            x = 46+step*k
            pix = (images[method][0].numpy()*255).round().astype(np.uint8)
            c.img.paste(Image.fromarray(pix).resize((size, size), Image.Resampling.NEAREST), (x, top+46))
            cx, cy = x+size/2, top+335
            if method == "diff":
                c.text((cx, cy), f"RMS   {chosen['change']:.2f} 灰度", 22, SUB, "mm")
                continue
            item = data["clean", sid]["raw"] if method == "clean" else group[method]
            a, b = int(item[R]), int(item[M])
            c.text((cx-9, cy), labels[a], 21, TEAL if a == y else AMBER, "rm", True)
            c.text((cx, cy), "/", 19, SUB, "mm")
            c.text((cx+9, cy), labels[b], 21, TEAL if b == y else AMBER, "lm", True)
            log.append(dict(**chosen, method=method, label=y, reference=ref, resnet=a, mobile=b,
                            ssim=item["ssim"], rmse=item["rmse"]))
    c.text((46, 1810), "图下依次为 ResNet-18（R）与冻结 MobileNet（M）的判定。绿色正确，橙色错误。分类使用未量化图，原图与输出按相同灰度显示。", 23, SUB)
    c.text((46, 1862), "按决策变化分组，取原图校正幅度最接近组内中位数的一张。仅第四列为放大后截断的绝对差。各组描述典型现象，不表示总体比例。", 23, SUB)
    c.save("output_examples")
    write_rows(run.DEST/"examples.csv", log)


if __name__ == "__main__":
    main()
