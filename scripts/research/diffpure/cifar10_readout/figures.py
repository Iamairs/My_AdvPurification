"""Draw the verified comparison and replay the preassigned CIFAR examples on the CPU."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.research.diffpure.cifar10_readout import report as r

DEST = r.DOC/"figures"
INK, MUTED, RULE = "#162C41", "#436076", "#D4E0E7"
GREEN, RED = "#007657", "#B33726"
COLORS = dict(mstar="#4B6192", shared="#007C6D", mirror="#AB510F")
NAMES = dict(mstar="MSTAR 同预算", shared="CIFAR 同预算", mirror="CIFAR 预训练")
LABELS = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")
ATTACKS = ("PGD-20", "FGSM", "AutoAttack")


@lru_cache(maxsize=32)
def font(size, bold):
    for path in ("msyhbd.ttc" if bold else "msyh.ttc", "NotoSansCJK-Regular.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise RuntimeError("A CJK font is required")


def label(draw, x, y, text, size=22, color=INK, anchor="lm", bold=False):
    draw.text((x, y), str(text), font=font(size, bold), anchor=anchor, fill=color)


def page(width, height, title, note):
    image = Image.new("RGB", (width, height), "#F1F5F8")
    draw = ImageDraw.Draw(image)
    label(draw, 46, 53, title, 36, bold=True)
    label(draw, 48, 104, note, 22, MUTED)
    return image, draw


def metric_chart(rows):
    data = {(row["metric"], row["group"]): row for row in rows}
    image, d = page(1620, 1270, "同一套净化方法换到 CIFAR-10 后，哪一步发生了变化？",
                    "每个数据集各取 200 张图，三种 8/255 固定攻击等权。每组只用该数据集的 ResNet-18。")
    metrics = [
        ("raw/probe", "原输入", "干净线性头"),
        ("matched100/probe", "匹配 100/100", "干净线性头"),
        ("first/probe", "强扣除 100/180", "干净线性头"),
        ("train_zero/probe", "本域标定", "干净线性头"),
        ("ddim01/probe", "实际轨迹首步", "干净线性头"),
        ("shared_guided/target", "双噪声参考", "MLP 接原头"),
        ("ddim20/original", "20 步末图", "原分类器"),
        ("shared_guided/original", "校正后图像", "原分类器")]
    d.rounded_rectangle((36, 145, 1584, 1148), 18, fill="white", outline=RULE)
    x0, span = 334, 700
    for i, key in enumerate(r.SETS):
        x = 1150+i*166
        label(d, x, 188, NAMES[key], 21, COLORS[key], "mm", True)
    label(d, 61, 188, "受扰准确率（%）", 23, bold=True)
    for k in range(0, 101, 20):
        x = x0+span*k//100
        label(d, x, 188, k, 20, MUTED, "mm")
        d.line((x, 219, x, 1120), fill=RULE, width=1)
    for i, (metric, title, source) in enumerate(metrics):
        y = 275+i*113
        d.line((55, y-57, 1563, y-57), fill=RULE, width=3 if i in (5,6) else 1)
        label(d, 61, y-16, title, 24, bold=True)
        label(d, 62, y+21, source, 20, MUTED)
        for j, key in enumerate(r.SETS):
            line = data[metric, key]
            color = COLORS[key]
            x, left, right = [x0+span*line[tag]/100 for tag in ("points", "low", "high")]
            yj = y+25*(j-1)
            d.line((left, yj, right, yj), color, width=4)
            for tick in (left, right):
                d.line((tick, yj-5, tick, yj+5), color, width=2)
            d.ellipse((x-7, yj-7, x+7, yj+7), fill=color)
            label(d, 1150+j*166, y, f"{line['points']:.1f}", 28, color, "mm", True)
    label(d, 47, 1185, "线段为按类重抽原图得到的 95% 区间。每个处理域的线性头仅用 500 张干净训练图拟合。", 21, MUTED)
    label(d, 47, 1227, "同预算组各用 2334 张干净图训练 25000 步。预训练组只替换扩散先验并重新拟合读出，分类器及测试图不变。", 21, MUTED)
    return image


def replay(records, manifest):
    import torch
    from advpur.common.artifacts import file_hash
    from advpur.research.diffpure.cifar10_readout import protocol as p, measure
    from advpur.research.diffpure.mstar_linear.resources import tensor_digest
    torch.set_num_threads(3)
    cfg = p.config()
    test = p.samples(cfg, "test")
    if test.ids != manifest["test_ids"] or test.stamp() != manifest["test"]:
        raise ValueError("Different test data")
    net, _ = p.classifier(cfg, test, "cpu")
    all_images = {}
    for prior in r.SETS[1:]:
        for name in r.ROUTES[:4]:
            target = p.output(cfg)/prior/("views_"+name+".pt")
            observed = records[prior][name]
            info = observed["illustrations"]
            if file_hash(target) != info["sha256"]:
                raise ValueError("Example file changed")
            samples = torch.load(target, map_location="cpu", weights_only=True)
            if (tuple(samples) != measure.EXAMPLES or tensor_digest(samples.values()) != info["pixels"]
                    or any(x.shape != (10,3,32,32) for x in samples.values())):
                raise ValueError("Example pixels changed")
            _, predictions = measure.describe(net, samples, "cpu", 10)
            for stage, pred in predictions.items():
                reference = observed["predictions"][stage]["original"][:10]
                if "".join(str(int(v)) for v in pred) != reference:
                    raise ValueError(f"CPU replay differed for {prior} {name} {stage}")
            all_images[prior, name] = samples
    for name in r.ROUTES[:4]:
        torch.testing.assert_close(all_images["shared", name]["raw"], all_images["mirror", name]["raw"],
                                   rtol=0, atol=0)
    torch.testing.assert_close(test.clean[:10], all_images["shared", "clean"]["raw"], rtol=0, atol=0)
    return all_images

def examples(records, manifest, images):
    panels = (("shared","clean","raw","干净图"), ("shared",None,"raw","受扰图"),
              ("shared",None,"first","100/180"),
              ("shared",None,"train_zero","本域标定"),
              ("shared",None,"ddim01","轨迹首步"), ("shared",None,"ddim20","20 步末图"),
              ("shared",None,"shared_guided","校正图"), ("mirror",None,"ddim20","20 步末图"),
              ("mirror",None,"shared_guided","校正图"))
    img, d = page(1740, 2350, "CIFAR-10 逐图对照　｜　固定每类第一张",
                  "干净图与三种攻击按原图编号配对。所有图像使用相同的 RGB 范围和最近邻放大。下方判别来自量化前的浮点图。")
    x0, pitch = 303, 165
    for left, right, title, color in ((0,1,"输入",INK), (2,6,"同预算 RGB 扩散模型",COLORS["shared"]),
                                      (7,8,"预训练扩散模型",COLORS["mirror"])):
        mid = x0+(left+right)*pitch/2
        label(d, mid, 163, title, 23, color, "mm", True)
        d.line((x0+left*pitch-74, 188, x0+right*pitch+74, 188), color, width=3)
    for col, (_, _, _, title) in enumerate(panels):
        label(d, x0+col*pitch, 217, title, 20, INK, "mm", True)
    for i in range(10):
        route = r.PRIMARY[i%3]
        y = 247+i*201
        d.rounded_rectangle((33,y-3,1707,y+190),12,fill="white",outline=RULE)
        label(d, 55, y+25, "真值   "+LABELS[i], 22, bold=True)
        label(d, 55, y+64, ATTACKS[i%3], 20, MUTED)
        label(d, 55, y+100, Path(manifest["test_ids"][i]).stem, 17, MUTED)
        label(d, 55, y+143, "原分类器", 19, MUTED)
        label(d, 55, y+172, "干净线性头", 19, MUTED)
        for j,(name, source, stage, _) in enumerate(panels):
            key = source or route
            x = x0+j*pitch
            tensor = images[name,key][stage][i].permute(1,2,0)
            symbol = Image.fromarray((tensor*255).round().byte().numpy())
            img.paste(symbol.resize((120,120), Image.Resampling.NEAREST), (x-60,y+5))
            for row, head in enumerate(("original", "probe")):
                predicted = int(records[name][key]["predictions"][stage][head][i])
                label(d, x, y+143+29*row, LABELS[predicted], 19, GREEN if predicted == i else RED, "mm", True)
    label(d, 46, 2291, "绿色表示判对，红色表示判错。100/180 与本域标定使用同一次噪声预测，轨迹首步和末图来自另外的 180/180 反向过程。", 21, MUTED)
    return img


def tradeoff(records):
    """Separate the main diagnostic from the subsequent reference intervention."""
    import csv
    from advpur.research.diffpure.cifar10_readout import followup
    followup.verify()
    _, groups = r.groups_from_archive(records)
    counts = {(v["group"],v["stage"]):v for v in r.summarized(groups) if v["head"] == "probe"}
    with (r.OUT/"matched_reference.csv").open(encoding="utf-8") as stream:
        reference = {(v["prior"],v["field"],v["view"]):v for v in csv.DictReader(stream)}
    image, d = page(1620, 1220, "为什么强扣除在两类图像上出现了相反的效果？",
                    "上图比较同域干净线性头，下图使用原分类器读图。受扰准确率均取三种固定攻击的平均值。")
    d.rounded_rectangle((36, 143, 1584, 646), 18, fill="white", outline=RULE)
    label(d, 62, 185, "一　同样加噪 100 档，改变网络条件与扣除量", 26, bold=True)
    for x, color, title in ((1080,MUTED,"干净图"), (1305,GREEN,"受扰图")):
        d.ellipse((x,175,x+17,192), fill=color)
        label(d, x+30, 184, title, 21, color, bold=True)
    x0, span = 475, 715
    for value in range(0,101,20):
        x = x0+span*value/100
        label(d, x, 242, value, 18, MUTED, "mm")
        d.line((x,266,x,610), fill=RULE)
    for text,x in (("干净 %",1290),("受扰 %",1395),("净下降",1505)):
        label(d,x,242,text,20,MUTED,"mm",True)
    for i,key in enumerate(r.SETS):
        cy = 320+i*115
        if i:
            d.line((58,cy-58,1560,cy-58),fill=RULE)
        label(d,62,cy,NAMES[key],23,COLORS[key],bold=True)
        for j,(stage, title) in enumerate((("matched100","匹配 100/100"),("first","强扣除 100/180"))):
            row = counts[key,stage]
            clean, perturbed = row["clean"]/2, row["avg_pct"]
            y = cy-24+48*j
            label(d,260,y,title,21)
            a,b = x0+clean*span/100,x0+perturbed*span/100
            d.line((a,y,b,y),fill="#ABC3CA",width=6)
            d.ellipse((a-9,y-9,a+9,y+9),fill=MUTED)
            d.ellipse((b-7,y-7,b+7,y+7),fill=GREEN,outline="white",width=1)
            for val,x,color in ((clean,1290,MUTED),(perturbed,1395,GREEN),(clean-perturbed,1505,INK)):
                label(d,x,y,f"{val:.1f}",22,color,"mm",True)
    d.rounded_rectangle((36,671,1584,1104),18,fill="white",outline=RULE)
    label(d,62,715,"二　只替换参考条件与配套 MLP，保留同一张 20 步末图",26,bold=True)
    label(d,1550,715,"探索性补充",22,COLORS["mirror"],"rm",True)
    for x,txt in ((715,"未校正末图"), (945,"原 100/180 校正"), (1190,"新 100/100 校正"),(1440,"新校正减原校正")):
        label(d,x,784,txt,21,MUTED,"mm",True)
    for i,prior in enumerate(r.SETS[1:]):
        for j,field in enumerate(("predictions","repeat")):
            y = 848+122*i+55*j
            if not j:
                label(d,66,y+26,NAMES[prior],23,COLORS[prior],bold=True)
                if i:
                    d.line((56,y-34,1560,y-34), fill=RULE)
            label(d,340,y,("主随机场","独立复测")[j],21)
            a,b,c = (float(reference[prior,field,k]["avg_pct"]) for k in ("ddim20","strong_guided","matched_guided"))
            for x,v,color in ((715,a,INK),(945,b,INK),(1190,c,GREEN)):
                label(d,x,y,f"{v:.2f}%",24,color,"mm",True)
            label(d,1440,y,f"{c-b:+.2f}",24,GREEN,"mm",True)
    label(d,48,1146,"差值单位为百分点。净下降为处理后的干净准确率减去受扰准确率。主随机场与复测使用相同原图，不能合并为两倍样本。",21,MUTED)
    label(d,48,1185,"100/100 参考是观察主结果后追加的对照。纯分类收益和输入图像的结构保真需要分开验证。",21,MUTED)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", action="store_true", help="Also verify and draw local float images")
    args = parser.parse_args()
    r.verify()
    records = r.read(r.OUT/"records.json")
    protocol = r.read(r.OUT/"protocol.json")
    DEST.mkdir(parents=True, exist_ok=True)
    _, groups = r.groups_from_archive(records)
    metric_chart(r.estimates(groups)).save(DEST/"comparison.png", optimize=True)
    if (r.OUT/"sensitivity.json").exists():
        tradeoff(records).save(DEST/"reference.png", optimize=True)
    if args.examples:
        manifest = protocol["manifest"]
        pixels = replay(records, manifest)
        examples(records, manifest, pixels).save(DEST/"examples.png", optimize=True)
        print("CPU replay verified 720 original predictions on saved RGB examples")


if __name__ == "__main__":
    main()
