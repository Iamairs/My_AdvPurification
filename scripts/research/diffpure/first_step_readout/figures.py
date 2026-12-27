"""Visualize the archived measurements and median examples, without changing evaluation."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

import readouts
from readouts import s, DOC, obs
from advpur.research.diffpure import first_step_readout as op

DEST = DOC.parent/"figures"
INK, MUTED, LINE, PAPER = "#142943", "#52647b", "#dce5ed", "#f2f6fa"
GOOD, RED, BLUE, TEAL = "#00685d", "#b63a33", "#2f64aa", "#047f72"
SCALE = 2


@lru_cache(maxsize=48)
def font(size, bold):
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    for path in (Path("C:/Windows/Fonts")/name, Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.exists():
            return ImageFont.truetype(str(path), size*SCALE)
    raise RuntimeError("Need Microsoft YaHei or Noto Sans CJK")


class Chart:
    def __init__(self, height, title, caption):
        self.size = (1600, height)
        self.image = Image.new("RGB", tuple(SCALE*k for k in self.size), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.put(46, 52, title, 36, INK, True)
        self.put(48, 101, caption, 21, MUTED)

    def put(self, x, y, text, size=22, color=INK, bold=False, anchor="lm"):
        self.draw.text((x*SCALE, y*SCALE), text, color, font(size, bold), anchor=anchor)

    def rect(self, x, y, w, h, color="white", radius=14):
        self.draw.rounded_rectangle(tuple(round(i*SCALE) for i in (x, y, x+w, y+h)),
                                    radius*SCALE, fill=color)

    def line(self, x, y, x2, y2, color=LINE, width=1):
        self.draw.line([x*SCALE, y*SCALE, x2*SCALE, y2*SCALE], fill=color, width=width*SCALE)

    def bar(self, x, y, v, color, width=255):
        self.rect(x, y-8, width, 16, "#e6eef4", 5)
        if v:
            self.rect(x, y-8, max(2, width*v/100), 16, color, 3)
        self.put(x+width+89, y, f"{v:.2f}%", 19, color, True, "rm")

    def chip(self, x, y, image, size=210):
        values = (image.squeeze().clamp(0, 1)*255).round().numpy().astype("uint8")
        view = Image.fromarray(values).resize((SCALE*size, SCALE*size), Image.Resampling.NEAREST)
        self.image.paste(view.convert("RGB"), (x*SCALE, y*SCALE))

    def save(self, file):
        DEST.mkdir(exist_ok=True, parents=True)
        self.image.resize(self.size, Image.Resampling.LANCZOS).save(DEST/file, optimize=True)


def overview():
    vals = {(r["route"], r["method"]): r for r in s.read_csv(DOC/"scores.csv")}
    g = Chart(922, "首步图里有多少可读的类别信息？",
              "MSTAR SOC  ·  413 张开发图  ·  当前 ResNet-18 的固定 PGD-10 输入  ·  各自使用 2334 张干净训练图拟合")
    g.rect(38, 146, 745, 481)
    g.rect(804, 146, 758, 481)
    g.put(67, 191, "01   改变观测与读出", 27, INK, True)
    g.put(832, 191, "02   只改变训练时的教师向量", 27, INK, True)
    g.put(67, 234, "干净图正确率", 19, BLUE, True)
    g.put(240, 234, "受扰图正确率", 19, GOOD, True)
    g.put(832, 234, "受扰图正确率", 19, GOOD, True)
    g.put(1003, 234, "同类内原片检索 Top-1", 19, RED, True)
    entries = [("mlp_raw", "原图 + MLP"), ("mlp_gaussian", "只加噪 + MLP"),
               ("first_plus", "首步 + 原分类头"), ("linear", "首步 + 线性回归"), ("mlp_full", "首步 + MLP")]
    for j, (key, label) in enumerate(entries):
        y = 289+70*j
        g.put(68, y+10, label, 21, INK, key == "mlp_full")
        for rt, color, d in (("clean", BLUE, -3), ("pgd", GOOD, 22)):
            g.bar(295, y+d, float(vals[rt, key]["pct"]), color, 352)
    for j, (key, label) in enumerate((("mlp_full", "本图干净特征"), ("mlp_within", "同类另一张图"),
                                      ("mlp_center", "训练类别均值"), ("mlp_shuffle", "全局打乱"))):
        y = 294+78*j
        g.put(833, y+9, label, 21, INK, j == 0)
        for key2, color, d in (("pct", GOOD, -3), ("within_top1", RED, 23)):
            g.bar(1046, y+d, float(vals["pgd", key][key2]), color, 377)
    g.put(832, 600, "同类图库每类 35 至 45 张，按原片平均随机命中率为 2.42%。", 18, MUTED)
    g.rect(38, 648, 1524, 192, "#e1eeef")
    g.put(67, 690, "把同类另一张图的干净特征当成训练目标，会损失什么？", 26, INK, True)
    contrasts = {r["score"]: r for r in s.read_csv(DOC/"differences.csv")
                 if r["route"] == "pgd" and r["method"] == "mlp_full" and r["baseline"] == "mlp_within"}
    for i, (metric, label, color) in enumerate((("hits", "分类差值", TEAL), ("top1", "同类原片检索差值", RED))):
        x = 68+747*i
        c = contrasts[metric]
        g.put(x, 756, label, 21, MUTED)
        g.put(x+198, 754, f"+{float(c['delta']):.2f} 个百分点", 29, color, True)
        g.put(x, 803, f"按类分层的配对 95% 区间  [{float(c['low']):.2f}, {float(c['high']):.2f}]", 20, MUTED)
    g.put(47, 878, "差值取本图配对减去同类替换。MLP 取三个训练种子的正确率均值，推理时没有合并模型。检索只用于事后检验。", 19, MUTED)
    g.save("readout.png")


def crossover():
    z = {r["method"]: r for r in s.read_csv(DOC/"factor_scores.csv") if r["route"] == "pgd"}
    cells = {(r["base"], r["source"]): r for r in s.read_csv(DOC/"swap.csv")
             if r["field"] == "plus" and r["mode"] == "equal"}
    g = Chart(849, "相近的像素差，为何造成不同的分类结果？",
              "固定 100 档加噪、180 档网络条件和同一份噪声预测  ·  每组只用 500 张训练图拟合  ·  413 张开发图  ·  三个种子均值")
    g.rect(38, 146, 725, 555)
    g.rect(785, 146, 777, 555)
    g.put(68, 190, "01   改变扣除预测量的系数", 26, INK, True)
    g.put(812, 190, "02   固定底图与读出，只换残留方向", 26, INK, True)
    g.put(67, 245, "当前来源 PGD-10", 20, MUTED)
    for i, text in enumerate(("小系数 100", "大系数 180")):
        g.put(460+i*178, 245, text, 21, BLUE if not i else GOOD, True, "mm")
        g.put(1138+i*244, 289, text+" 残留", 20, INK, True, "mm")
    entries = [("图像距原片的 RMSE", "image_rmse"), ("干净与受扰输出差 RMS", "paired_rmse"),
               ("输出差与输入差的方向余弦", "input_cos"), ("真类分数间隔", "margin"), ("读出正确率", "pct")]
    natural = {r["base"]: r for r in s.read_csv(DOC/"swap.csv") if r["field"] == "plus"
               and r["mode"] == "natural" and r["base"] == r["source"]}
    for j, (label, key) in enumerate(entries):
        y = 315+j*67
        g.line(67, y-33, 733, y-33)
        g.put(67, y, label, 20, INK, j == 4)
        for i, method in enumerate(("lower", "first")):
            table = natural if key == "input_cos" else z
            v = float(table[method][key])
            display = f"{v:+.3f}" if key == "input_cos" else f"{v:.2f}" + ("%" if key == "pct" else "")
            g.put(460+i*178, y, display, 26 if j == 4 else 23, BLUE if not i else GOOD, True, "mm")
    g.put(67, 649, "灰度范围 0 至 255。方向余弦按原片求均值。", 19, MUTED)
    g.put(812, 237, "两种输出差逐图缩至较小幅度，裁剪前平均均为 2.66 灰度。", 19, MUTED)
    for i, name in enumerate(("lower", "first")):
        y = 325+130*i
        for row, label in enumerate((("小系数", "100"), ("大系数", "180"))[i]):
            g.put(909, y+39+32*row, label+("底图" if not row else ""), 21, INK, not row, "mm")
        for j, source in enumerate(("lower", "first")):
            x = 1021+244*j
            v = float(cells[name, source]["pct"])
            g.rect(x, y, 233, 117, "#f9e3dc" if v < 70 else ("#e4edfa" if v < 90 else "#d7f0e9"), 10)
            g.put(x+116, y+55, f"{v:.2f}%", 33, RED if v < 70 else (BLUE if v < 90 else GOOD), True, "mm")
    g.put(812, 618, "横向比较时只换差值。纵向比较时，底图和相应读出一起变化。", 19, MUTED)
    g.put(812, 657, "同一底图上，换方向分别提高 42.37 和 5.25 个百分点。", 20, INK, True)
    g.rect(38, 726, 1524, 89, "#e2eaef")
    g.put(64, 768, "底图是干净图的同噪声输出。残留是受扰输出减去底图。这项诊断需要干净图，表中交叉结果不能当成可部署的防御准确率。", 20, INK)
    g.save("direction.png")


@torch.no_grad()
def examples():
    ctx = readouts.context()
    values = readouts.obtain(ctx)
    dev, fc = ctx["dev"], ctx["fc"]
    labels, ids = dev["y"], dev["ids"]
    fields = [r for r in s.read_csv(DOC/"fields_items.csv") if r["route"] == "pgd"]
    if [r["sample"] for r in fields] != ids:
        raise ValueError("Wrong order of inputs")
    all_hits = torch.tensor([sum(int(r[t]) == int(r["label"]) for t in ("a", "neg_a", "b", "neg_b")) for r in fields])
    gallery = values["clean"]["raw", 0]
    vectors = values["pgd"]["mlp_full", 2501]
    classification = fc(vectors)
    before = fc(values["pgd"]["first_plus", 0])
    rank = op.retrieval(vectors, gallery, labels)["rank"]
    sim = F.normalize(vectors.double()) @ F.normalize(gallery.double()).T
    nearest = sim.masked_fill(labels[:, None] != labels[None, :], -torch.inf).argmax(1)
    names = ctx["spec"]["classifier"]["classes"]
    parts = [obs.batch(ctx["meta"], j, ids[j:j+obs.BATCH]) for j in range(0, len(ids), obs.BATCH)]
    img = torch.cat([h["pgd"]["plus"]["image"] for h in parts])
    noisy = dev["raw_current"]+ctx["field"]*ctx["meta"][0]["sigma"]["100"]
    rmse = op.pixel_rms(img-dev["raw"])
    ok = (before.argmax(1) != labels) & (classification.argmax(1) == labels)
    groups = (("分类对，找回原片", ok & (rank == 1)), ("分类对，原片未排第一", ok & (rank > 1)), ("换噪声仍判错", all_hits == 0))
    g = Chart(1090, "三张受扰图从加噪到读出的过程",
              "第四层 MLP 2501  ·  当前来源 PGD-10  ·  取各组首步图 RMSE 的中位样本  ·  统一灰度范围 0 至 255，未做单图拉伸")
    for j, label in enumerate(("干净原片", "受扰输入", "加入高斯噪声", "首步估计图", "同类检索第一名")):
        g.put(153+232*j, 163, label, 23, INK, True, "mm")
    g.put(1219, 163, "原头和 MLP 读取同一首步图", 21, INK, True)
    rows = []
    for ii, (group, mask) in enumerate(groups):
        idx = torch.where(mask)[0]
        i = int(idx[rmse[idx].argsort()[(len(idx)-1)//2]])
        j = int(nearest[i])
        if (rank[i] == 1) != (j == i):
            raise ValueError("Ambiguous gallery score")
        top = 198+260*ii
        g.rect(32, top-9, 1532, 242)
        for col, tensor in enumerate((dev["raw"][i], dev["raw_current"][i], noisy[i], img[i], dev["raw"][j])):
            g.chip(47+232*col, top+7, tensor)
        label = names[int(labels[i])]
        original, pred = [names[int(z[i].argmax())] for z in (before, classification)]
        n = int((labels == labels[i]).sum())
        color = GOOD if pred == label else RED
        g.put(1218, top+31, group, 23, color, True)
        g.put(1218, top+75, f"{label}   /   {Path(ids[i]).stem}", 21, INK, True)
        g.put(1218, top+113, f"原头  {original}     MLP  {pred}", 19, INK)
        g.put(1218, top+151, f"同类排名  {int(rank[i])} / {n}", 19, MUTED)
        g.put(1218, top+189, f"首步 RMSE  {float(rmse[i]):.2f}", 19, MUTED)
        rows.append(dict(group=group, n=len(idx), sample=ids[i], label=label, head=original, mlp=pred, rank=float(rank[i]),
                         peers=n, nearest=ids[j], rmse=float(rmse[i]), four_hits=int(all_hits[i])))
    g.put(47, 1002, "前两组要求原分类头读首步图出错、MLP 判对。第三组要求两个随机场及各自反号四次均错。", 19, MUTED)
    g.put(47, 1045, "最后一列展示同类图库里特征余弦最高的干净图，只用于事后检索。推理不查图库，MLP 输出 512 维向量。", 19, MUTED)
    g.save("examples.png")
    s.write_rows(DOC/"examples.csv", rows)
    print(rows)


if __name__ == "__main__":
    overview()
    crossover()
    examples()
