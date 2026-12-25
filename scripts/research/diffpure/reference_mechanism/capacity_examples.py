"""Visualize real archived SOC images and their paired reference effects on CPU."""
import numpy as np
from PIL import Image

from common import begin, evaluation, json_hash, load, read, read_csv
import capacity_endpoint as run
from capacity_outcomes import examples, paired_data
from mechanism_plot import Canvas, INK, TEAL, AMBER, SUB

COLUMNS = (("clean", "干净原图"), ("raw", "实际输入"), ("ddim", "无引导末图"), ("old", "原生参考校正"),
           ("new", "新参考校正"), ("delta", "新校正量 ×32"), ("diff", "新旧输出之差 ×32"))


def images(case, cohort, views, info, records):
    i, rt = case["index"], case["route"]
    j = i//info["batch"]*info["batch"]
    mapped = run.local.sw.MAP.get(rt)
    if mapped is None:
        stored = load(run.local.ROOT/f"{j:04d}.pt", [info["local"], j])
        base = stored["images"][rt]["ddim"][i-j]
    else:
        base = cohort[mapped][i]
    result = dict(clean=views["clean"][i], raw=views[rt][i], ddim=base)
    for name, folder, protocol in (("old", run.original.ROOT, info["previous"]),
                                   ("new", run.ROOT, json_hash(info))):
        cached = load(folder/f"{j:04d}.pt", [protocol, j])
        selected = [r for r in cached["rows"] if r["sample"] == case["sample"] and
                    r["route"] == rt and r["method"] == "pair2"]
        if len(selected) != 1 or any(str(selected[0][k]) != records[name][k]
                                     for k in ("resnet", "mobile", "label", "reference")):
            raise ValueError(f"Different cached decisions at {case['sample']}")
        result[name] = cached["images"][rt, "pair2"][i-j]
        distance = float((result[name]-base).square().mean().sqrt())*255
        if abs(distance-float(records[name]["change"])) > 1e-4:
            raise ValueError(f"Unmatched endpoint at {case['sample']}")
    for key, other in (("delta", "ddim"), ("diff", "old")):
        result[key] = (result["new"]-result[other]).abs()
    return result


def main():
    spec = begin()
    labels = spec["classifier"]["classes"]
    _, _, transfer, _ = run.local.fi.readers(spec, "cpu")
    cohort = evaluation(spec)
    ids, _, views, _ = run.local.sw.cases(spec, run.local.sw.cohort(spec, "test", "cpu"), transfer)
    info = read(run.DEST/"protocol.json")
    names, data = paired_data()
    if (ids != names or ids != cohort["ids"] or json_hash(ids) != info["split"] or
            info["previous"] != json_hash(read(run.original.DEST/"protocol.json"))):
        raise ValueError("Unexpected SOC identities or original protocol")
    cases = examples(names, data)
    if read_csv(run.DEST/"examples.csv") != [{k: str(v) for k, v in t.items()} for t in cases]:
        raise ValueError("Rebuild the registered example selection first")
    c = Canvas("18    /    MSTAR SOC     ·     2,425 张     ·     正反观测     ·     相同 DDIM-20 末图和校正步幅",
               "更换首步参考后，哪一个分类器改变了判定？", (2010, 1920))
    step, size = 277, 256
    for i, (_, label) in enumerate(COLUMNS):
        c.text((46+i*step+size/2, 184), label, 24, INK, "mm", True)
    for j, case in enumerate(cases):
        idx, rt, y = case["index"], case["route"], int(case["label"])
        group = data[rt][idx]
        pix = images(case, cohort, views, info, group)
        kind = {"res8_pgd": "R 来源 PGD", "mob8_pgd": "M 来源 PGD", "clean": "干净输入"}[rt]
        top = 231+389*j
        line = (f"{j+1}    {case['title']}    ·    组内 {case['n']} 张    ·    {kind}    ·    {case['sample']}"
                f"    ·    真实 {labels[y]}    ·    参考 {labels[int(case['old_reference'])]} → {labels[int(case['new_reference'])]}")
        c.text((46, top+8), line, 24, INK, bold=True)
        for k, (method, _) in enumerate(COLUMNS):
            x = 46+step*k
            diff = method in ("delta", "diff")
            img = pix[method][0]
            scale = case["amplification"] if diff else 1
            array = ((img*scale).clamp(0, 1).numpy()*255).round().astype(np.uint8)
            c.img.paste(Image.fromarray(array).resize((size, size), Image.Resampling.NEAREST), (x, top+46))
            cx, cy = x+size/2, top+335
            if diff:
                c.text((cx, cy), f"RMS   {float(img.square().mean().sqrt())*255:.2f} 灰度", 22, SUB, "mm")
                continue
            row = data["clean"][idx]["raw"] if method == "clean" else group[method]
            a, b = int(row["resnet"]), int(row["mobile"])
            c.text((cx-9, cy), labels[a], 21, TEAL if a == y else AMBER, "rm", True)
            c.text((cx, cy), "/", 19, SUB, "mm")
            c.text((cx+9, cy), labels[b], 21, TEAL if b == y else AMBER, "lm", True)
    c.text((46, 1810), "图下注明 ResNet-18（R）与 MobileNet（M）的判定，绿色正确，橙色错误。分类使用未量化图。前五列灰度一致，后两列是放大后截断的绝对差。", 23, SUB)
    c.text((46, 1864), "新参考用多档 42026 和配套读出，原生参考用原模型和原读出。按新校正量 RMS 选最接近各组中位数的一张。示例用于描述现象，组间可重叠。", 23, SUB)
    c.save("capacity_examples")


if __name__ == "__main__":
    main()
