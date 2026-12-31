"""Plots from verified tables, plus fixed-index MSTAR crops on one common gray scale."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT/"docs/research/diffpure/mstar_linear/local_preconditioning"
RESULTS = DOC/"results"
OUT = DOC/"figures"
sys.path.insert(0, str(ROOT/"src"))

INK = "#152e40"
DIM = "#4a6476"
BG = "#f1f5f6"
GRID = "#d8e2e7"
RED = "#b64a31"
TEAL = "#007563"
BLUE = "#2557a0"
OCHRE = "#a56b0e"
PURPLE = "#704b98"
TAGS = {"raw": "受扰输入", "direct": "原 direct75", "condition": "只加条件", "global": "全局预条件",
        "gaussian": "局部高斯", "paired": "局部配对", "regression": "非扩散回归", "full_input": "整图条件",
        "linear_input": "局部线性", "linear": "加噪后线性"}
COLORS = {"direct": INK, "gaussian": OCHRE, "paired": TEAL, "condition": BLUE, "global": PURPLE,
          "raw": DIM, "regression": "#905024", "full_input": "#aa3467"}


def load(path):
    with (RESULTS/path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(None)
def font(size, bold):
    for name in ("msyhbd.ttc" if bold else "msyh.ttc", "NotoSansCJK-Regular.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("A Chinese font is needed")


def txt(d, pos, label, size=22, color=INK, anchor="lm", bold=False):
    d.text(pos, str(label), font=font(size, bold), fill=color, anchor=anchor)


def sheet(w, h, title, intro):
    page = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(page)
    txt(d, (46, 53), title, 39, bold=True)
    txt(d, (48, 108), intro, 22, DIM)
    return page, d


def save(page, name):
    OUT.mkdir(parents=True, exist_ok=True)
    page.save(OUT/(name+".png"), optimize=True)


def panel(d, box, title, units, segments, limits, labels, fmt="g"):
    x, y, width, height = box
    d.rounded_rectangle((x, y, x+width, y+height), 18, fill="white", outline=GRID)
    txt(d, (x+27, y+40), title, 25, bold=True)
    txt(d, (x+27, y+83), units, 18, DIM)
    lo, hi, ticks = limits
    left, right, top, bottom = x+88, x+width-38, y+159, y+height-63
    xpos = lambda i: left+(i-1)*(right-left)/19
    ypos = lambda v: bottom-(v-lo)*(bottom-top)/(hi-lo)
    for v in np.linspace(lo, hi, ticks):
        d.line((left, ypos(v), right, ypos(v)), fill=GRID, width=2)
        txt(d, (left-13, ypos(v)), format(v, fmt), 18, DIM, "rm")
    for i in (1, 5, 10, 15, 20):
        txt(d, (xpos(i), bottom+27), i, 19, DIM, "mm")
    lx = x+28
    for (name, values, color), label in zip(segments, labels, strict=True):
        pts = [(xpos(i+1), ypos(float(v))) for i, v in enumerate(values)]
        if len(pts) != 20 or any(b < top-1 or b > bottom+1 for _, b in pts):
            raise ValueError(name)
        d.line(pts, fill=color, width=4, joint="curve")
        for i in (0, 4, 9, 14, 19):
            a, b = pts[i]
            d.ellipse((a-5, b-5, a+5, b+5), fill=color)
        d.line((lx, y+120, lx+25, y+120), fill=color, width=4)
        txt(d, (lx+34, y+120), label, 18, color)
        lx += 61+int(font(18, False).getlength(label))


def trajectory():
    rows = [r for r in load("linear.csv") if r["window"] == "8" and r["shift"] == "0"]
    def series(key, color):
        return key, [float(r[key]) for r in rows], color

    img, d = sheet(1640, 860, "局部尺度在反向扩散的哪个阶段有用？",
                   "413 张验证原片   /   ResNet-18 固定 PGD-10   /   原 direct75 的 120 档 DDIM 轨迹   /   横轴为反向步骤")
    panel(d, (42, 157, 762, 570), "线性重建在实际状态上的误差", "均方误差，单位为灰度平方，越低越好",
          [series("common", INK), series("gaussian", OCHRE), series("paired", TEAL), series("matched", BLUE)],
          (320, 460, 8), ["全局", "局部高斯", "局部配对", "组内错位"])
    panel(d, (828, 157, 770, 570), "低起伏区域的直通系数", "按受扰输入窗标准差分组，展示最低一组",
          [series("k_forward0", RED), series("k_real0", TEAL)], (0., 1., 6), ["按前向公式计算", "实际轨迹回归"], ".1f")
    txt(d, (46, 775), "前中段打乱尺度位置会增加误差。末步低起伏区域按前向公式会保留 88% 的局部偏差，实际轨迹回归值只有 29%。", 23, bold=True)
    txt(d, (46, 819), "组内错位只交换同一原片、相近亮度与边缘强度区域的尺度。此图诊断线性支路，整网性能需另行评估。", 20, DIM)
    save(img, "trajectory")


def steps():
    models = ("direct", "condition", "global", "gaussian", "paired")
    tables = {k: load("steps/"+k+".csv") for k in models}
    img, d = sheet(1640, 870, "完整扩散轨迹中的图像恢复与分类判别",
                   "100 张验证原片   /   同一高斯场与固定 PGD-10   /   每步使用本次预测的干净图   /   横轴为反向步骤")
    for idx, (key, label, units) in enumerate((("ssim", "图像结构保真", "SSIM，越高越好"),
                                              ("accuracy", "受扰图恢复后的分类", "原 ResNet-18 正确率，越高越好"))):
        segments = [(k, [float(r[key]) for r in tables[k]], COLORS[k]) for k in models]
        limits, fmt = ((.44, .52, 5), ".2f") if key == "ssim" else ((0., 1., 6), ".1f")
        panel(d, (42+idx*786, 157, 770, 580), label, units, segments, limits, [TAGS[k] for k in models], fmt)
    txt(d, (46, 784), "相同 4,000 步微调预算，同一共享 U-Net 起点。全程不使用 MLP、类别标签或方位信息引导。", 22, bold=True)
    txt(d, (46, 828), "此图用于开发集机制分析。独立 200 张原片的跨攻击结果另外列出。", 20, DIM)
    save(img, "steps")

def comparison(folder):
    rows = [r for r in load(folder+"/macro.csv") if r["run"].endswith("_120")]
    rows = [r for r in rows if r["run"][:-4] in TAGS]
    n = len(rows)
    img, d = sheet(1650, 318+75*n, "相同起始噪声下的跨攻击对照",
                   "200 张独立于前两轮的原片   /   3 个攻击来源 × 3 种固定攻击   /   9 组等权   /   所有模型读取相同末图")
    x0, x1, x2 = 307, 790, 1273
    for x, label in [(54, "模型"), (x0, "被攻击分类器正确率 ↑"), (x1, "图像 SSIM ↑"), (x2, "RMSE ↓")]:
        txt(d, (x, 166), label, 23, bold=True)
    for i, row in enumerate(rows):
        y = 225+75*i
        method = row["run"][:-4]
        c = COLORS.get(method, DIM)
        d.rounded_rectangle((39, y-31, 1611, y+33), 9, fill="white")
        txt(d, (56, y), TAGS[method], 22, c, bold=True)
        for x, name, length, hi, fmt in ((x0, "origin", 333, 1., ".2%"), (x1, "ssim", 333, 1., ".4f"),
                                         (x2, "rmse", 207, max(float(r["rmse"]) for r in rows), ".2f")):
            v = float(row[name])
            d.rounded_rectangle((x, y-10, x+length, y+10), 5, fill=BG)
            bar = round(length*max(v, 0)/hi)
            if bar:
                d.rounded_rectangle((x, y-10, x+bar, y+10), min(5, bar//2), fill=c)
            txt(d, (x+length+15, y), format(v, fmt), 20, bold=True)
    txt(d, (49, 236+75*n), "扩散组从 120 档开始，均走完 20 步 DDIM。RMSE 使用 0–255 灰度级。原片在不同攻击间复用。", 21, INK)
    txt(d, (49, 278+75*n), "原分类器上的固定攻击用于检验图像恢复，不代表针对完整净化链的自适应鲁棒性。", 20, DIM)
    save(img, "comparison")


def examples():
    from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as p, evaluate as ev
    cfg = p.configuration()
    seed = cfg["local_preconditioning"]["test_seed"]
    attack = "resnet18/pgd_8_255"
    models = ("raw", "direct", "condition", "global", "gaussian", "paired")
    names = p.read_json(ev.cross.TABLES/"protocol.json")["classes"]
    protocol, original = ev.read(cfg, "test", "raw", 120, seed, "clean")
    records = [original]+[ev.read(cfg, "test", method, 120, seed, attack)[1] for method in models]
    indices = (0, 23, 75, 148)
    for error in (False, True):
        title = "与同一原片的绝对误差" if error else "相同受扰输入下的净化图像"
        intro = ("左列为干净原片，其他列为绝对误差。误差 48 灰度级及以上统一显示为白色。" if error else
                 "所有图像统一按 0–255 显示。每格下方为 ResNet-18 预测，绿色表示判对，红色表示判错。")
        page, d = sheet(1660, 1450, title, intro)
        for j, title in enumerate(["原片"]+[TAGS[k] for k in models]):
            txt(d, (150+226*j, 173), title, 22, INK, "mm", True)
        for i, pos in enumerate(indices):
            for j, result in enumerate(records):
                x, y = 48+j*226, 206+i*285
                pic = result["output"][pos, 0]
                if error and j:
                    pic = (pic-original["output"][pos, 0]).abs()*(255/48)
                image = Image.fromarray((pic*255).round().clamp(0, 255).byte().numpy())
                page.paste(image.resize((204, 204), Image.Resampling.NEAREST), (x, y))
                label = protocol["labels"][pos]
                pred = int(result["scores"]["resnet18"][pos])
                mark = ("原片 "+names[label] if not j else "RMSE %.2f" % result["scores"]["rmse"][pos]) if error else names[pred]
                txt(d, (x+102, y+229), mark, 20, (INK if error else TEAL if label == pred else RED), "mm", True)
                detail = ("编号 %03d" % pos if not j else "SSIM %.3f" % result["scores"]["ssim"][pos])
                txt(d, (x+102, y+258), detail, 17, DIM, "mm")
        txt(d, (48, 1376), "按固定编号展示 4 张测试原片。攻击为针对 ResNet-18 的 PGD-20，预算 8/255，所有扩散组使用相同的高斯场。", 21, INK)
        txt(d, (48, 1416), "每张图的真实类别按行依次为 "+"、".join(names[protocol["labels"][k]] for k in indices)+"。", 20, DIM)
        save(page, "errors" if error else "examples")



def oracle():
    names = {"original": "不替换", "mean_only": "只换均值", "scale_only": "只换标准差",
             "unet_only": "只换 U-Net 条件", "skip_only": "只换输出公式", "early": "只换前 10 步",
             "late": "只换后 10 步", "both": "全程两条路径都换"}
    results = {r["case"]: r for r in load("oracle/summary.csv")}
    page, d = sheet(1590, 925, "局部统计量从哪条路径影响分类？",
                    "验证专用干预   /   100 张原片   /   受扰初态、加噪场、模型权重保持不变   /   只替换指定位置的干净统计量")
    for x, t in [(57, "替换位置"), (368, "判对张数"), (801, "净增"), (985, "两条路径差异均方 ↓"), (1370, "SSIM ↑")]:
        txt(d, (x, 171), t, 23, bold=True)
    for i, (case, name) in enumerate(names.items()):
        r = results[case]
        hue = TEAL if case in ("skip_only", "late", "both") else INK
        y = 228+i*72
        d.rounded_rectangle((39, y-30, 1551, y+31), 9, fill="white")
        txt(d, (58, y), name, 21, hue, bold=True)
        n = int(r["correct"])
        ref = int(results["original"]["correct"])
        d.rounded_rectangle((368, y-9, 688, y+9), 3, fill=GRID)
        d.rectangle((368, y-9, 368+3.2*ref, y+9), fill=DIM)
        if n > ref:
            d.rectangle((368+3.2*ref, y-9, 368+3.2*n, y+9), fill=TEAL)
        txt(d, (705, y), n, 21, hue, bold=True)
        txt(d, (805, y), f"{n-ref:+d}", 21, hue, bold=True)
        v = float(r["residual_mse"])
        d.rounded_rectangle((985, y-9, 1245, y+9), 3, fill=BG)
        d.rounded_rectangle((985, y-9, 985+26*v, y+9), 3, fill=OCHRE)
        txt(d, (1263, y), f"{v:.2f}", 20, bold=True)
        txt(d, (1370, y), f"{float(r['ssim']):.4f}", 20, bold=True)
    txt(d, (49, 821), "只替换输出公式就能判回与全部替换相同的 19 张，但真实统计量也只使 SSIM 增加约 0.005。", 23, bold=True)
    txt(d, (49, 868), "差异均方比较同一高斯场下受扰与干净输入的两张末图，单位为灰度平方。真实干净统计量不能用于部署。", 20, DIM)
    save(page, "oracle")


def mechanism():
    page, d = sheet(1640, 1010, "统计量更接近原片，为什么分类却更差？",
                    "200 个测试编号   /   九组固定攻击   /   8×8 窗   /   比较同一随机场下的干净净化图与受扰净化图")
    data = [r for r in load("mechanism/routes.csv") if r["group"] == "all" and r["model"] != "raw"]
    names = [("mean_slope", "沿均值扰动方向的投影", TEAL, ".3f"), ("detail_slope", "沿块内扰动方向的投影", OCHRE, ".3f"),
             ("hit", "被攻击分类器正确率", BLUE, ".2%")]
    d.rounded_rectangle((37, 144, 1603, 575), 19, fill="white", outline=GRID)
    txt(d, (60, 190), "净化模型", 23, bold=True)
    for j, (_, title, color, _) in enumerate(names):
        txt(d, (294+437*j, 190), title, 22, color, bold=True)
    for i, row in enumerate(data):
        y = 263+65*i
        txt(d, (60, y), TAGS[row["model"]], 21, INK, bold=True)
        for col, (key, _, color, fmt) in enumerate(names):
            x, v = 294+437*col, float(row[key])
            d.rounded_rectangle((x, y-9, x+309, y+9), 4, fill=BG)
            d.rounded_rectangle((x, y-9, x+309*v, y+9), 4, fill=color)
            txt(d, (x+322, y), format(v, fmt), 20, color, bold=True)
    txt(d, (49, 630), "与原片比较，局部配对版的误差变化可分成三部分", 25, bold=True)
    parts = load("test/structure.csv")
    diffs = []
    for label, key in (("块均值", "mean_error"), ("块标准差", "scale_error"), ("块内亮暗对应", "alignment_error")):
        a, b = [np.mean([float(v[key]) for v in parts if v["run"] == m+"_120" and v["group"] != "clean"])
                for m in ("direct", "paired")]
        diffs.append((label, b-a))
    for j, (title, v) in enumerate(diffs+[("总均方误差", sum(v for _, v in diffs))]):
        x = 43+394*j
        d.rounded_rectangle((x, 687, x+370, 825), 14, fill="white", outline=GRID)
        txt(d, (x+24, 725), title, 21, INK, bold=True)
        txt(d, (x+24, 781), f"{v:+.2f}", 32, RED if v > 0 else TEAL, bold=True)
    txt(d, (49, 884), "相对原 direct75，均值方向投影约翻倍，块内方向投影几乎不变。投影系数衡量幅度，不等同于能量比例。", 22, bold=True)
    txt(d, (49, 936), "下方为配对版减去原模型，单位为灰度平方。块内亮暗对应项的变化又可分为对比度变化和相关性变化。", 20, DIM)
    save(page, "mechanism")


def regional():
    page, d = sheet(1620, 930, "全图 SSIM 的改善主要来自哪些位置？",
                    "HRSID 与 SSDD 各 100 张舰船裁片   /   冻结迁移   /   以原 direct75 为参照   /   标注只在输出之后使用")
    data = load("regions/external.csv")
    d.rounded_rectangle((40, 148, 1580, 704), 19, fill="white", outline=GRID)
    areas = [("in_box", "中心在标注框内", TEAL), ("near_box", "窗口与框相交", OCHRE),
             ("outside", "窗口完全不接触标注框", BLUE)]
    for j, (x, label) in enumerate(((68, "数据与输入"), (405, "SSIM 增益的构成"), (1220, "框内增益"), (1396, "框外增益"))):
        txt(d, (x, 199), label, 23, bold=True)
    for i, (ds, mode) in enumerate([("HRSID", "clean"), ("HRSID", "random_sign"),
                                    ("SSDD", "clean"), ("SSDD", "random_sign")]):
        row = {r["region"]: r for r in data if (r["dataset"], r["mode"]) == (ds, mode)}
        total = sum(float(row[k]["contribution"]) for k, _, _ in areas)
        y = 281+i*94
        txt(d, (68, y), ds+("   干净" if mode == "clean" else "   随机符号"), 22, INK, bold=True)
        left = 405
        for k, _, color in areas:
            share = float(row[k]["contribution"])/total
            width = share*716
            d.rectangle((left, y-20, left+width, y+20), fill=color)
            if k == "outside":
                txt(d, (left+width/2, y), f"{share:.1%}", 21, "white", "mm", True)
            left += width
        for j, k in enumerate(("in_box", "outside")):
            txt(d, (1220+176*j, y), f"{float(row[k]['delta']):+.4f}", 22, TEAL if not j else BLUE, bold=True)
    for j, (_, label, color) in enumerate(areas):
        x = (72, 500, 949)[j]
        d.rectangle((x, 642, x+25, 664), fill=color)
        txt(d, (x+40, 653), label, 21, color)
    txt(d, (49, 764), "标注框内也有改善。由于完全不接触标注框的区域更大，且局部改善更明显，绝大部分全图增益来自这些位置。", 22, bold=True)
    txt(d, (49, 822), "条形显示各区域对全图 SSIM 增量的占比，右侧为各区域内部 SSIM 的变化。框外指完全不接触标注框的窗口。", 20, DIM)
    txt(d, (49, 869), "标注框包含背景。±8/255 的随机符号输入仅用于检查保真，未用于评估针对舰船分类器的攻击。", 20, DIM)
    save(page, "regions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", choices=["trajectory", "steps", "comparison", "examples", "oracle", "mechanism", "regions"])
    parser.add_argument("--folder", default="test")
    args = parser.parse_args()
    for key in args.figures:
        if key == "comparison":
            comparison(args.folder)
        else:
            {"steps": steps, "trajectory": trajectory, "examples": examples, "oracle": oracle,
             "mechanism": mechanism, "regions": regional}[key]()
